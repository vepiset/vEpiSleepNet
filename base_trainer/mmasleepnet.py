'''
Author: hupeng
Date: 2025-08-18
Description: change Attention based MultiModal Sleep Staging Network to adjust the input shape([1,1,3000]----[1,38,15000])
'''
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np


class MultiChannelFeatureExtractor(nn.Module):
    def __init__(self, channels):
        super(MultiChannelFeatureExtractor, self).__init__()
        drate = 0.5
        
        # 时间特征提取分支 - 减少下采样
        self.temporal_features = nn.Sequential(
            nn.Conv1d(channels, 64, kernel_size=32, stride=4, padding=16),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(0.01),
            nn.Dropout(drate),
            
            nn.Conv1d(64, 128, kernel_size=16, stride=2, padding=8),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.01),
            nn.Dropout(drate),
            
            nn.Conv1d(128, 256, kernel_size=8, stride=2, padding=4),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(0.01),
            nn.Dropout(drate),
            
            nn.Conv1d(256, 512, kernel_size=4, stride=2, padding=2),
            nn.BatchNorm1d(512),
            nn.LeakyReLU(0.01)
        )
        
        # 频率特征提取分支 - 使用更大的感受野
        self.spectral_features = nn.Sequential(
            nn.Conv1d(channels, 64, kernel_size=256, stride=32, padding=128),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(0.01),
            nn.Dropout(drate),
            
            nn.Conv1d(64, 128, kernel_size=64, stride=8, padding=32),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.01),
            nn.Dropout(drate),
            
            nn.Conv1d(128, 256, kernel_size=16, stride=4, padding=8),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(0.01),
            nn.Dropout(drate),
            
            nn.Conv1d(256, 512, kernel_size=8, stride=2, padding=4),
            nn.BatchNorm1d(512),
            nn.LeakyReLU(0.01)
        )
        
        self.channel_adapter = nn.Conv1d(1024, 256, kernel_size=1)
        self.dropout = nn.Dropout(drate)
    
    def forward(self, x):
        # 处理不同维度的输入
        if len(x.shape) == 2:
            x = x.unsqueeze(1)
        
        # 提取时间特征
        temporal = self.temporal_features(x)
        spectral = self.spectral_features(x)
        
        # print(f"Temporal features: {temporal.shape}")
        # print(f"Spectral features: {spectral.shape}")
        
        # 时间维度对齐
        min_length = min(temporal.size(2), spectral.size(2))
        temporal = temporal[:, :, :min_length]
        spectral = spectral[:, :, :min_length]
        
        # 特征拼接
        combined = torch.cat([temporal, spectral], dim=1)
        combined = self.channel_adapter(combined)
        combined = self.dropout(combined)
        
        # print(f"Combined features: {combined.shape}")
        
        return combined


class SELayer(nn.Module):
    def __init__(self, channel, reduction=4):
        super(SELayer, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, h, w = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y


class SEBasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1, reduction=4):
        super(SEBasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.se = SELayer(out_channels, reduction)
        
        self.downsample = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        identity = x
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.se(out)
        
        if self.downsample is not None:
            identity = self.downsample(x)
        
        out += identity
        out = self.relu(out)
        
        return out


class MMASleepNet(nn.Module):
    def __init__(self):
        super(MMASleepNet, self).__init__()
        
        # 配置参数
        self.input_channels = 38
        self.d_model = 128
        self.nhead = 8
        self.num_layers = 2
        self.num_classes = 5
        
        # 特征提取
        self.feature_extractor = MultiChannelFeatureExtractor(self.input_channels)
        
        # 注意力机制
        self.attention = nn.MultiheadAttention(embed_dim=256, num_heads=8, batch_first=True)
        
        # Transformer编码器
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=256,
            nhead=8,
            dim_feedforward=512,
            dropout=0.1,
            activation='gelu',
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        
        # 分类器
        self.classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, self.num_classes)
        )
        
        # 自适应池化层
        self.adaptive_pool = nn.AdaptiveAvgPool1d(64)  # 固定输出序列长度

    def forward(self, x):
        batch_size = x.size(0)
        
        # print(f"Input shape: {x.shape}")
        
        # 特征提取
        features = self.feature_extractor(x)
        
        # 调整特征维度
        b, c, t = features.size()
        # print(f"Features before reshaping: {features.shape}")
        
        # 重塑为适合Transformer的格式 (batch, seq_len, features)
        # 确保序列长度合理
        if t > 1000:
            # 如果序列太长，进行下采样
            target_length = 256
            features = F.interpolate(features, size=target_length, mode='linear', align_corners=False)
            t = target_length
        
        # 转置以适应Transformer输入 (batch, seq_len, features)
        features = features.permute(0, 2, 1)
        # print(f"Features for transformer: {features.shape}")
        
        # Transformer编码
        encoded = self.transformer(features)
        # print(f"After transformer: {encoded.shape}")
        
        # 全局平均池化
        pooled = encoded.mean(dim=1)
        # print(f"After pooling: {pooled.shape}")
        
        # 分类
        output = self.classifier(pooled)
        # print(f"Output shape: {output.shape}")
        
        return output


if __name__ == '__main__':
    # 测试模型
    model = MMASleepNet()
    x = torch.randn(16, 38, 15000)
    
    # 添加详细的调试信息
    print("Testing model with input shape:", x.shape)
    
    y = model(x)
    print("Final output shape:", y.shape)