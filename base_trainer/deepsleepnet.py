import torch
import torch.nn as nn
import torch.nn.functional as F 

'''
Author: hupeng
Date: 2025-08-15
Description: change_deepsleepnet_network to adjust the input shape([1,1,3000]----[1,38,15000])
'''

Fs = 500  # 更新采样频率为500Hz

class CNN1(nn.Module):  # 时间特征分支（小卷积核）
    def __init__(self, training=False):
        super(CNN1, self).__init__()  # 修复super初始化
        
        # 第一层卷积
        self.conv1 = nn.Conv1d(in_channels=38, out_channels=64,  # 输入38通道
                              kernel_size=int(Fs/2),  # 250点(0.5秒)
                              stride=int(Fs/16),     # 31.25点，取整为32点(0.064秒)
                              padding=125,           # 保持输出尺寸
                              bias=False)
        self.bn1 = nn.BatchNorm1d(num_features=64)   # 明确设置特征数
        
        # 第二层卷积
        self.conv2 = nn.Conv1d(64, 128, kernel_size=8, stride=1, padding=4, bias=False)
        self.bn2 = nn.BatchNorm1d(num_features=128)
        
        # 第三层卷积（新增，原结构有多个卷积）
        self.conv3 = nn.Conv1d(128, 128, kernel_size=8, stride=1, padding=4, bias=False)
        self.bn3 = nn.BatchNorm1d(num_features=128)
        
        # 第四层卷积（新增，原结构有多个卷积）
        self.conv4 = nn.Conv1d(128, 128, kernel_size=8, stride=1, padding=4, bias=False)
        self.bn4 = nn.BatchNorm1d(num_features=128)
        
        # 池化和dropout
        self.pool1 = nn.MaxPool1d(kernel_size=8, stride=8)
        self.pool2 = nn.MaxPool1d(kernel_size=4, stride=4)
        self.dropout = nn.Dropout(p=0.5)

    def forward(self, x):  
        # 输入形状: (batch, 38, 15000)
        x = F.relu(self.bn1(self.conv1(x)))      # -> (batch, 64, 计算长度)
        x = self.dropout(self.pool1(x))          # -> (batch, 64, 约300)
        
        x = F.relu(self.bn2(self.conv2(x)))      # -> (batch, 128, 约300)
        x = F.relu(self.bn3(self.conv3(x)))      # -> (batch, 128, 约300)
        x = F.relu(self.bn4(self.conv4(x)))      # -> (batch, 128, 约300)
        x = self.pool2(x)                        # -> (batch, 128, 约75)
        return x

class CNN2(nn.Module):  # 频率特征分支（大卷积核）
    def __init__(self, training=False):
        super(CNN2, self).__init__()  # 修复super初始化
        
        # 第一层卷积
        self.conv1 = nn.Conv1d(in_channels=38, out_channels=64,  # 输入38通道
                              kernel_size=int(Fs*4),  # 2000点(4秒)
                              stride=int(Fs/2),       # 250点(0.5秒)
                              padding=1000,           # 保持输出尺寸
                              bias=False)
        self.bn1 = nn.BatchNorm1d(num_features=64)
        
        # 第二层卷积
        self.conv2 = nn.Conv1d(64, 128, kernel_size=6, stride=1, padding=3, bias=False)
        self.bn2 = nn.BatchNorm1d(num_features=128)
        
        # 第三层卷积（新增，原结构有多个卷积）
        self.conv3 = nn.Conv1d(128, 128, kernel_size=6, stride=1, padding=3, bias=False)
        self.bn3 = nn.BatchNorm1d(num_features=128)
        
        # 第四层卷积（新增，原结构有多个卷积）
        self.conv4 = nn.Conv1d(128, 128, kernel_size=6, stride=1, padding=3, bias=False)
        self.bn4 = nn.BatchNorm1d(num_features=128)
        
        # 池化和dropout
        self.pool1 = nn.MaxPool1d(kernel_size=4, stride=4)
        self.pool2 = nn.MaxPool1d(kernel_size=2, stride=2)
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):  
        # 输入形状: (batch, 38, 15000)
        x = F.relu(self.bn1(self.conv1(x)))      # -> (batch, 64, 计算长度)
        x = self.dropout(self.pool1(x))           # -> (batch, 64, 约30)
        
        x = F.relu(self.bn2(self.conv2(x)))       # -> (batch, 128, 约30)
        x = F.relu(self.bn3(self.conv3(x)))       # -> (batch, 128, 约30)
        x = F.relu(self.bn4(self.conv4(x)))       # -> (batch, 128, 约30)
        x = self.pool2(x)                         # -> (batch, 128, 约15)
        return x

class DeepSleepNet(nn.Module):
    def __init__(self, training=False):
        super(DeepSleepNet, self).__init__()  # 修复super初始化
        self.training = training
        self.cnn1 = CNN1(training=self.training)
        self.cnn2 = CNN2(training=self.training)
        self.dropout = nn.Dropout(0.5)
        
        # LSTM层（双向，输入特征为2个CNN通道和）
        self.lstm = nn.LSTM(256, 512, bidirectional=True, batch_first=False)
        
        # 全连接层
        self.fc = nn.Linear(1024, 1024)  # 双向LSTM输出是1024=512*2
        self.final_layer = nn.Linear(1024, 5)  # 5个睡眠阶段

    def forward(self, x):
        # 输入形状: (batch_size, 38, 15000)
        temp1 = x.clone()
        
        # 并行处理两个分支
        x = self.cnn1(x)       # 时间分支 -> (batch, 128, T1)
        temp1 = self.cnn2(temp1)  # 频率分支 -> (batch, 128, T2)
        
        # 统一两个分支的时间步长度（取最小值）
        min_timesteps = min(x.size(2), temp1.size(2))
        x = x[:, :, :min_timesteps]        # (batch, 128, min_timesteps)
        temp1 = temp1[:, :, :min_timesteps]  # (batch, 128, min_timesteps)
        
        # 在通道维度连接两个CNN的输出
        x = torch.cat((x, temp1), dim=1)  # (batch, 256, min_timesteps)
        
        # 交换维度：时间步在前（LSTM输入要求）
        x = x.permute(2, 0, 1)  # (timesteps, batch, features=256)
        
        # LSTM前向传播
        lstm_out, _ = self.lstm(x)  # (timesteps, batch, 1024)
        
        # 取最后一个时间步
        x = lstm_out[-1]  # (batch, 1024)
        
        # 全连接层处理
        temp2 = x.clone()
        temp2 = self.fc(temp2)  # (batch, 1024)
        
        x = F.relu(self.fc(x))  # (batch, 1024)
        x = self.dropout(x)
        
        # 残差连接（可选）
        x = torch.add(x, temp2)
        x = self.dropout(x)
        
        # 最终分类层
        output = self.final_layer(x)  # (batch, 5)
        return output

if __name__ == '__main__':
    # 测试模型
    model = DeepSleepNet()
    x = torch.randn(1, 38, 15000)
    y = model(x)
    print("y.shape:", y.shape)
