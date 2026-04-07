'''
Author: hupeng
Date: 2025-08-15
Description: change_AttnSleep_network to adjust the input shape([1,1,3000]----[1,38,15000])
'''
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from copy import deepcopy

class SELayer(nn.Module):
    def __init__(self, channel, reduction=16):
        super(SELayer, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1)
        return x * y.expand_as(x)

class SEBasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None, reduction=16):
        super(SEBasicBlock, self).__init__()
        # 确保卷积核大小匹配
        self.conv1 = nn.Conv1d(inplanes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm1d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv1d(planes, planes, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(planes)
        self.se = SELayer(planes, reduction)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.se(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.relu(out)

        return out

class MRCNN_38ch(nn.Module):
    def __init__(self, afr_reduced_cnn_size=30):
        super(MRCNN_38ch, self).__init__()
        drate = 0.5
        
        # 时间特征分支 (短时特征)
        self.features1 = nn.Sequential(
            nn.Conv1d(38, 64, kernel_size=50, stride=6, padding=25, bias=False),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.MaxPool1d(kernel_size=8, stride=2, padding=4),
            nn.Dropout(drate),
            
            nn.Conv1d(64, 128, kernel_size=8, stride=1, padding=4, bias=False),
            nn.BatchNorm1d(128),
            nn.GELU(),
            
            nn.Conv1d(128, 128, kernel_size=8, stride=1, padding=4, bias=False),
            nn.BatchNorm1d(128),
            nn.GELU(),
            
            nn.MaxPool1d(kernel_size=4, stride=4, padding=2)
        )
        
        # 频域特征分支 (长时特征)
        self.features2 = nn.Sequential(
            nn.Conv1d(38, 64, kernel_size=400, stride=50, padding=200, bias=False),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.MaxPool1d(kernel_size=4, stride=2, padding=2),
            nn.Dropout(drate),
            
            nn.Conv1d(64, 128, kernel_size=6, stride=1, padding=3, bias=False),
            nn.BatchNorm1d(128),
            nn.GELU(),
            
            nn.Conv1d(128, 128, kernel_size=6, stride=1, padding=3, bias=False),
            nn.BatchNorm1d(128),
            nn.GELU(),
            
            nn.MaxPool1d(kernel_size=2, stride=2, padding=1)
        )
        
        # 通道适配器 - 解决维度不匹配问题
        self.channel_adapter = nn.Sequential(
            nn.Conv1d(256, 128, kernel_size=1, stride=1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True)
        )
        
        # AFR层 - 使用正确的输入通道
        self.inplanes = 128  # 匹配channel_adapter的输出通道
        self.AFR = self._make_layer(SEBasicBlock, afr_reduced_cnn_size, 1)
        
        self.dropout = nn.Dropout(drate)
    
    def _make_layer(self, block, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv1d(self.inplanes, planes * block.expansion,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(planes * block.expansion),
            )

        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample))
        self.inplanes = planes * block.expansion
        for i in range(1, blocks):
            layers.append(block(self.inplanes, planes))

        return nn.Sequential(*layers)

    def forward(self, x):
        # 并行处理两个特征分支
        x1 = self.features1(x)
        x2 = self.features2(x)
        
        # 调整时间维度
        min_timesteps = min(x1.size(2), x2.size(2))
        x1 = x1[:, :, :min_timesteps]
        x2 = x2[:, :, :min_timesteps]
        
        # 合并特征
        x_concat = torch.cat((x1, x2), dim=1)  # (batch, 256, timesteps)
        x_concat = self.channel_adapter(x_concat)  # (batch, 128, timesteps)
        x_concat = self.dropout(x_concat)
        x_concat = self.AFR(x_concat)  # (batch, afr_reduced_cnn_size, timesteps)
        return x_concat

def clones(module, N):
    return nn.ModuleList([deepcopy(module) for _ in range(N)])

class MultiHeadedAttention(nn.Module):
    def __init__(self, h, d_model, dropout=0.1):
        super(MultiHeadedAttention, self).__init__()
        assert d_model % h == 0
        self.d_k = d_model // h
        self.h = h
        
        # 创建投影层
        self.W_Q = nn.Linear(d_model, d_model)
        self.W_K = nn.Linear(d_model, d_model)
        self.W_V = nn.Linear(d_model, d_model)
        
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x):
        # x: (batch, timesteps, d_model)
        # 生成 Q, K, V
        Q = self.W_Q(x)
        K = self.W_K(x)
        V = self.W_V(x)
        
        batch_size, timesteps, _ = x.size()
        
        # 调整形状用于多头注意力
        Q = Q.view(batch_size, -1, self.h, self.d_k).transpose(1, 2)
        K = K.view(batch_size, -1, self.h, self.d_k).transpose(1, 2)
        V = V.view(batch_size, -1, self.h, self.d_k).transpose(1, 2)
        
        # 计算注意力得分
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        attn_probs = F.softmax(scores, dim=-1)
        attn_probs = self.dropout(attn_probs)
        
        # 应用注意力权重
        context = torch.matmul(attn_probs, V)
        
        # 合并多头结果
        context = context.transpose(1, 2).contiguous().view(batch_size, timesteps, self.h * self.d_k)
        
        return self.out_proj(context)

class LayerNorm(nn.Module):
    def __init__(self, features, eps=1e-6):
        super(LayerNorm, self).__init__()
        self.a_2 = nn.Parameter(torch.ones(features))
        self.b_2 = nn.Parameter(torch.zeros(features))
        self.eps = eps

    def forward(self, x):
        # 计算均值和标准差
        mean = x.mean(dim=-1, keepdim=True)
        std = x.std(dim=-1, keepdim=True)
        
        # 使用维度正确的归一化参数
        return self.a_2 * (x - mean) / (std + self.eps) + self.b_2

class SublayerOutput(nn.Module):
    def __init__(self, size, dropout):
        super(SublayerOutput, self).__init__()
        self.norm = LayerNorm(size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, sublayer):
        # 修复这里的关键错误 - 使用正确的sublayer调用方式
        return x + self.dropout(sublayer(self.norm(x)))

class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super(PositionwiseFeedForward, self).__init__()
        self.w_1 = nn.Linear(d_model, d_ff)
        self.w_2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.w_2(self.dropout(F.gelu(self.w_1(x))))

class EncoderLayer(nn.Module):
    def __init__(self, size, self_attn, feed_forward, dropout):
        super(EncoderLayer, self).__init__()
        self.self_attn = self_attn
        self.feed_forward = feed_forward
        self.sublayer = clones(SublayerOutput(size, dropout), 2)
        self.size = size

    def forward(self, x):
        # 修复这里的关键错误 - 使用lambda函数确保单参数传递
        x = self.sublayer[0](x, lambda x: self.self_attn(x))
        return self.sublayer[1](x, self.feed_forward)

class TCE(nn.Module):
    def __init__(self, layer, N):
        super(TCE, self).__init__()
        self.layers = clones(layer, N)
        self.norm = LayerNorm(layer.size)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return self.norm(x)

class AttnSleep_38ch(nn.Module):
    def __init__(self, num_classes=5):
        super(AttnSleep_38ch, self).__init__()
        
        # 模型参数
        N = 2  # TCE层数
        d_model = 64  # 减少维度以降低计算复杂度
        d_ff = 96
        h = 4
        dropout = 0.1
        afr_reduced_cnn_size = 30  # MRCNN的输出维度
        
        # 特征提取器
        self.mrcnn = MRCNN_38ch(afr_reduced_cnn_size)
        
        # 维度投影层 - 解决维度不匹配
        self.dim_projector = nn.Linear(afr_reduced_cnn_size, d_model)
        
        # 注意力模块
        attn = MultiHeadedAttention(h, d_model, dropout)
        ff = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.tce = TCE(EncoderLayer(d_model, deepcopy(attn), deepcopy(ff), dropout), N)
        
        # 全局池化和分类
        self.fc = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_classes)
        )

    def forward(self, x):
        # 输入: (batch, 38, 15000)
        x_feat = self.mrcnn(x)  # (batch, afr_reduced_cnn_size, timesteps)
        x_feat = x_feat.transpose(1, 2)  # (batch, timesteps, afr_reduced_cnn_size)
        
        # 维度投影
        x_projected = self.dim_projector(x_feat)  # (batch, timesteps, d_model)
        
        # Transformer编码
        encoded_features = self.tce(x_projected)  # (batch, timesteps, d_model)
        
        # 池化
        pooled = torch.mean(encoded_features, dim=1)  # 全局平均池化 (batch, d_model)
        
        # 分类
        final_output = self.fc(pooled)
        return final_output


if __name__ == '__main__':
    # 测试模型
    model = AttnSleep_38ch()
    x = torch.randn(16, 38, 15000)
    y = model(x)
    print("y.shape:", y.shape)