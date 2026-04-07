import sys

sys.path.append('.')

import timm
import random
import torchaudio
import torch.nn as nn
import torch
import torch.nn.functional as F
from collections import OrderedDict

#from lib.core.base_trainer.resnet1d import ResNet1D, ResNetBlock1D


class AUG(nn.Module):
    def __init__(self, ):
        super().__init__()

    def forward(self, x):
        bs = x.size(0)
        for i in range(bs):
            if random.uniform(0, 1) < 0.5:
                x[i, ...] = self.pitch_shift_spectrogram(x[i, ...])
            if random.uniform(0, 1) < 0.0:
                x[i, ...] = self.time_shift_spectrogram(x[i, ...])

        return x

    def do_cut_out(self, x):

        h = 128
        w = 128
        line_width = random.randint(1, 8)

        if random.uniform(0, 1) < 0.5:
            ##in H
            start = random.randint(0, w - line_width)
            x[:, :, start:start + line_width] = 0
        else:
            start = random.randint(0, h - line_width)
            x[:, start:start + line_width, :] = 0

        return x

    def pitch_shift_spectrogram(self, spectrogram):
        """ Shift a spectrogram along the frequency axis in the spectral-domain at
        random
        """
        nb_cols = spectrogram.size(1)
        max_shifts = nb_cols // 50  # around 5% shift
        nb_shifts = random.randint(-max_shifts, max_shifts)

        return torch.roll(spectrogram, nb_shifts, dims=[1])

    def time_shift_spectrogram(self, spectrogram):
        """ Shift a spectrogram along the frequency axis in the spectral-domain at
        random
        """
        nb_cols = spectrogram.size(2)
        max_shifts = nb_cols // 2  # around 100% shift
        nb_shifts = random.randint(-max_shifts, max_shifts)

        return torch.roll(spectrogram, nb_shifts, dims=[2])


class Transform(nn.Module):
    def __init__(self, ):
        super().__init__()
        self.wave_transform = torchaudio.transforms.Spectrogram(n_fft=256, hop_length=16, power=1, pad_mode='reflect')

    def forward(self, x):
        image = self.wave_transform(x)
        return image


def weight_init(m):
    if isinstance(m, nn.Linear):
        nn.init.xavier_normal_(m.weight)
        nn.init.constant_(m.bias, 0)

    elif isinstance(m, nn.Conv2d):
        nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')

    elif isinstance(m, nn.BatchNorm2d):
        nn.init.constant_(m.weight, 1)
        nn.init.constant_(m.bias, 0)

class TinyConvNet(nn.Module):
    def __init__(self, num_classes=5,conv1_ch=128):
        super().__init__()
        self.conv1 = nn.Conv1d(42, conv1_ch, 25, 16)
        self.batchnorm1 = nn.BatchNorm1d(conv1_ch)
        self.maxpool1 = nn.MaxPool1d(8, 8)
        self.dropout1 = nn.Dropout()
        self.conv2 = nn.Conv1d(conv1_ch, 8, 1)
        self.batchnorm2 = nn.BatchNorm1d(8)
        self.conv3 = nn.Conv1d(8, 8, 1)
        self.batchnorm3 = nn.BatchNorm1d(8)
        self.conv4 = nn.Conv1d(8, 8, 1)
        self.batchnorm4 = nn.BatchNorm1d(8)
        self.maxpool2 = nn.MaxPool1d(4, 4)
        self.flatten = nn.Flatten()
        self.dropout2 = nn.Dropout()
        self.fc = nn.Linear(232, num_classes, bias=True)
        weight_init(self.fc)

    def forward(self, x):
        old_shape = x.shape
        x = F.relu(self.batchnorm1(self.conv1(x)))
        print(x.shape)
        x = self.dropout1(self.maxpool1(x))
        print(x.shape)
        x = F.relu(self.batchnorm2(self.conv2(x)))
        print(x.shape)
        x = F.relu(self.batchnorm3(self.conv3(x)))
        print(x.shape)
        x = F.relu(self.batchnorm4(self.conv4(x)))
        print(x.shape)
        x = self.maxpool2(x)
        print(x.shape)
        x = self.flatten(x)
        print(x.shape)
        last_features = self.dropout2(x)
        x = self.fc(last_features)
        return x



class MLP(nn.Module):

    def __init__(self, feature_size):
        super().__init__()

        self.linear1 = nn.Linear(feature_size, 32)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(0.3)
        self.linear2 = nn.Linear(32, 64)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(0.3)
        self.linear3 = nn.Linear(64, 128)
        self.relu3 = nn.ReLU()
        self.dropout3 = nn.Dropout(0.3)

    def forward(self, x):
        x = self.linear1(x)
        x = self.relu1(x)
        x = self.dropout1(x)

        x = self.linear2(x)
        x = self.relu2(x)
        x = self.dropout2(x)

        x = self.linear3(x)
        x = self.relu3(x)
        x = self.dropout3(x)

        return x


class Net(nn.Module):
    def __init__(self, num_classes=5, add_channel=0):
        super().__init__()

        self.preprocess = Transform()

        self.model = timm.create_model('resnet18',
                                       pretrained=True,
                                       in_chans=23)

        self.avg_pooling = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(0.5)
        self.fc_1 = nn.Linear(1024, 64, bias=True)
        self.fc_2 = nn.Linear(64, num_classes, bias=True)
        self.fc = nn.Linear(512,num_classes,bias=True)
        #self.wave_encoder = ResNet1D(74, ResNetBlock1D, [2, 2, 2, 2])
        self.base_feature = MLP(5)
        self.video_feature = MLP(6)
        self.add_feature = MLP(11)
        self.add_video_more = MLP(12)
        self.seq_avg_pooling = nn.AvgPool1d(kernel_size=197)
        self.vit_fc = nn.Linear(768, 1)
        #weight_init(self.fc_1)
        #weight_init(self.fc_2)

    def forward(self, x):
        # do preprocess
        bs = x.size(0)
        ###
        # reshaped_tensor = x.view(bs, 1, 42, 20, 750)
        # reshaped_and_permuted_tensor = reshaped_tensor.permute(0, 1, 3, 2, 4)
        # x = reshaped_and_permuted_tensor.reshape(bs, 1, 42 * 20, 750)
        x = self.preprocess(x)
        x = self.model.forward_features(x)
        fm = self.avg_pooling(x)
        fm = fm.view(bs, -1)
        feature = self.dropout(fm)
        x = self.fc(feature)
        return x


class BasicBlock(nn.Module):
    def __init__(self,in_ch, out_ch, std=2):
        super(BasicBlock, self).__init__()
        self.stride = std

        self.conv1 = nn.Conv1d(in_channels=in_ch, out_channels=out_ch, kernel_size=13, stride=1, padding=6, bias=False)

        self.bn1 = nn.BatchNorm1d(num_features=out_ch)
        self.relu1 = nn.ReLU()
        # self.dropout = nn.Dropout(p=0.2)
        self.conv2 = nn.Conv1d(in_channels=out_ch, out_channels=out_ch, kernel_size=13, stride=std, padding=6, bias=False)
        self.bn2 = nn.BatchNorm1d(num_features=out_ch)
        self.relu2 = nn.ReLU()

        self.maxpool = nn.MaxPool1d(kernel_size=3, stride=std, padding=1)

    def forward(self, x):
        signal = x
        out = self.conv1(signal)
        out = self.bn1(out)
        out = F.relu(out)
        # signal = self.dropout(signal)
        out = self.conv2(out)
        out = self.bn2(out)
        out = F.relu(out)

        if self.stride!=1:
            x = self.maxpool(x)
        out = out + x
        # print('signal',signal.shape)
        return out


class ResnetBlock(nn.Module):
    def __init__(self, block, block_stride, in_channel=1, out_channel=32):
        super(ResnetBlock, self).__init__()
        self.block_nem = len(block_stride)
        self.in_channel = in_channel
        self.out_channel = out_channel

        self.head = self._make_head()
        self.in_channel = self.out_channel

        self.layers = self._make_layers(block, block_stride, self.out_channel)
        self.tail = self._make_tail()

        self.tail_maxpool = nn.MaxPool1d(kernel_size=3, stride=4,padding=1)

        self.lstm = nn.LSTM(input_size=32, hidden_size=32, num_layers=1, batch_first=True)
        self.classifier = self._make_classifier()


    def init_state(self):
        state = (torch.zeros(size=(1, self.current_batch, 32)),
                 torch.zeros(size=(1, self.current_batch, 32)))
        return state

    def _make_classifier(self):
        classifier = nn.Sequential()
        classifier.add_module('fc1', nn.Linear(in_features=469*32, out_features=512))
        classifier.add_module('bn1', nn.BatchNorm1d(512))
        classifier.add_module('silu', nn.SiLU())
        classifier.add_module('dropout1', nn.Dropout(p=0.3))
        classifier.add_module('fc2', nn.Linear(in_features=512, out_features=64))
        classifier.add_module('fc3', nn.Linear(in_features=64, out_features=4))
        return classifier


    def _make_layers(self, block, block_stride, out_channel):
        layers = []
        for i in range(len(block_stride)):
            stride = block_stride[i]
            layers.append(('basicblock_{}'.format(i), block(self.in_channel, out_channel, std=stride)))
            self.in_channel = out_channel
        return nn.Sequential(OrderedDict(layers))

    def _make_head(self):
        head = nn.Sequential()
        head.add_module('conv1', nn.Conv1d(in_channels=self.in_channel, out_channels=self.out_channel,\
                                           kernel_size=33, stride=1, padding=16, bias=False))
        head.add_module('bn1', nn.BatchNorm1d(num_features=self.out_channel))
        head.add_module('relu1', nn.ReLU())
        return head

    def _make_tail(self):
        tail = nn.Sequential()
        tail.add_module('conv1', nn.Conv1d(in_channels=self.in_channel, out_channels=self.out_channel, \
                                           kernel_size=3, stride=4, padding=1, bias=False))
        tail.add_module('bn1', nn.BatchNorm1d(num_features=self.out_channel))
        tail.add_module('relu1', nn.ReLU())
        # tail.add_module('dropout', nn.Dropout(p=0.2))
        return tail


    def forward(self, x):
        self.current_batch = len(x)
        self.state = self.init_state()
        device = torch.device("cuda" if x.is_cuda else "cpu")
        self.state = (self.state[0].to(device), self.state[1].to(device))

        out = self.head(x)
        # (bn, 23, 15000)-->(bn, out_channel, 15000)
        #print('out1:',out.shape)
        out = self.layers(out)
        # (bn, out_channel, 15000)-->(bn, out_channel, 1875)
        # print('out2:', out.shape)
        out = self.tail_maxpool(out) + self.tail(out)
        # (bn, out_channel, 1875)-->(bn, out_channel, 469)
        # print('out3:', out.shape)
        out = torch.permute(out,[0,2,1])
        # (bn, out_channel, 469)-->(bn, 469, out_channel)
        #print('out4:', out.shape)
        out, state = self.lstm(out, self.state)
        # (bn, 469, out_channel)-->(bn, 469, out_channel)
        #print('out5:', out.shape)
        out = out.reshape(self.current_batch, -1)
        # (bn, 469, out_channel)-->(bn, 469*32)
        # print('out6:', out.shape)
        out = self.classifier(out)
        # (bn, 469*32)-->(bn, 4)
        #print('out7:', out.shape)
        return out


if __name__ == '__main__':
    #import torch

    dummy_input = torch.randn(8, 23, 15000, device='cpu')
    model = ResnetBlock(block=BasicBlock, block_stride=[1,1,2,1,2,1,2,1], in_channel=23, out_channel=32).to("cpu")
    x = model(dummy_input)
    # model = Net()
    # x = model(dummy_input)
