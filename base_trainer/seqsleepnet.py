import torch
import torch.nn as nn
import torch.nn.functional as F 

'''
Author: hupeng
Date: 2025-08-15
Description: change_seqsleepnet_network to adjust the input shape([1,1,3000]----[1,38,15000])
'''

Fs = 500  # 采样率 500Hz

class FrameEncoder(nn.Module):
    """
    帧编码器 (处理单个时间窗)
    """
    def __init__(self):
        super(FrameEncoder, self).__init__()
        # 适应38通道输入的卷积层
        self.conv1 = nn.Sequential(
            nn.Conv1d(
                in_channels=38, 
                out_channels=64,
                kernel_size=int(Fs*0.3),  # 150点(0.3秒)
                stride=int(Fs/25),  # 20点(0.04秒)
                padding=75,  # 保持输出尺寸
                bias=False
            ),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2),
            nn.Dropout(0.5)
        )
        
        self.conv2 = nn.Sequential(
            nn.Conv1d(
                64, 128, 
                kernel_size=15,  # 0.03秒
                stride=1,
                padding=7,  # 保持尺寸
                bias=False
            ),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2),
            nn.Dropout(0.5)
        )

    def forward(self, x):
        # x: (batch, 38, frame_length) -> 单个时间窗数据
        x = self.conv1(x)
        x = self.conv2(x)
        return x


class EpochEncoder(nn.Module):
    """
    周期编码器 (处理完整30秒周期)
    """
    def __init__(self, rnn_type='gru'):
        super(EpochEncoder, self).__init__()
        self.frame_encoder = FrameEncoder()
        
        # 自适应池化统一输出尺寸
        self.adaptive_pool = nn.AdaptiveAvgPool1d(100)
        
        # 双向RNN编码时间序列
        self.rnn_type = rnn_type.lower()
        self.rnn_hidden_size = 512
        if self.rnn_type == 'gru':
            self.rnn = nn.GRU(
                input_size=128*100,  # FrameEncoder输出展平后的大小
                hidden_size=self.rnn_hidden_size,
                bidirectional=True,
                batch_first=True
            )
        else:
            self.rnn = nn.LSTM(
                input_size=128*100,
                hidden_size=self.rnn_hidden_size,
                bidirectional=True,
                batch_first=True
            )
            
    def forward(self, x):
        # x: (batch, num_windows, 38, frame_len)
        batch_size, num_windows, channels, frame_len = x.size()
        
        # 处理每个时间窗 - 使用reshape确保内存连续性
        x = x.reshape(-1, channels, frame_len)  # (batch*num_windows, channels, frame_len)
        
        # 帧级特征提取
        frame_features = self.frame_encoder(x)  # (batch*num_windows, 128, output_len)
        
        # 统一特征尺寸
        frame_features = self.adaptive_pool(frame_features)  # (batch*num_windows, 128, 100)
        
        # 展平特征 - 确保内存连续性
        frame_features = frame_features.reshape(
            batch_size * num_windows, -1
        )  # (batch*num_windows, 128*100)
        
        # 恢复序列维度
        frame_features = frame_features.view(
            batch_size, num_windows, -1
        )  # (batch, num_windows, 128*100)
        
        # RNN处理时间序列
        if self.rnn_type == 'gru':
            rnn_out, _ = self.rnn(frame_features)  # (batch, num_windows, 1024)
        else:
            # 处理LSTM的隐藏状态
            h0 = torch.zeros(2, batch_size, self.rnn_hidden_size).to(frame_features.device)
            c0 = torch.zeros(2, batch_size, self.rnn_hidden_size).to(frame_features.device)
            rnn_out, _ = self.rnn(frame_features, (h0, c0))
        
        # 取最后一个时间步
        return rnn_out[:, -1, :]


class SeqSleepNet(nn.Module):
    """
    完整的SeqSleepNet模型
    """
    def __init__(self, num_classes=5, rnn_type='gru'):
        super(SeqSleepNet, self).__init__()
        self.rnn_type = rnn_type
        
        # 完整周期编码器
        self.epoch_encoder = EpochEncoder(rnn_type)
        
        # 分类层
        self.fc = nn.Sequential(
            nn.Linear(1024, 512),  # 双向RNN输出是1024
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )

    def create_windows(self, x):
        """
        手动创建时间窗而不是使用unfold，确保内存连续性
        """
        window_size = int(Fs * 3)  # 3秒时间窗 (1500点)
        step_size = int(Fs * 0.3)  # 0.3秒步长 (150点)
        total_len = x.size(2)
        
        # 计算窗口数量
        num_windows = (total_len - window_size) // step_size + 1
        
        # 预分配内存
        batch_size, channels, _ = x.size()
        windows = torch.zeros(
            (batch_size, num_windows, channels, window_size),
            dtype=x.dtype, device=x.device
        )
        
        # 填充窗口
        for i in range(num_windows):
            start = i * step_size
            end = start + window_size
            windows[:, i, :, :] = x[:, :, start:end]
            
        return windows

    def forward(self, x):
        # x: (batch_size, 38, 15000) - 30秒周期@500Hz
        
        # 1. 使用自定义方法分窗处理
        x = self.create_windows(x)  # (batch, num_windows, 38, window_size)
        
        # 2. 每个30秒周期作为输入
        epoch_features = self.epoch_encoder(x)  # (batch, 1024)
        
        # 3. 分类
        return self.fc(epoch_features)

if __name__ == '__main__':
    # 测试模型
    model = SeqSleepNet()
    x = torch.randn(16, 38, 15000)
    y = model(x)
    print("y.shape:", y.shape)
