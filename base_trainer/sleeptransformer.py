import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)
        self.max_len = max_len

    def forward(self, x):
        # x shape: (batch, seq_len, d_model)
        seq_len = x.size(1)
        if seq_len > self.max_len:
            # 如果序列长度超过最大长度，使用插值
            pe = F.interpolate(self.pe.transpose(1, 2), size=seq_len, mode='linear', align_corners=False)
            pe = pe.transpose(1, 2)
        else:
            pe = self.pe[:, :seq_len, :]
        
        return x + pe


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads, dropout=0.1):
        super(MultiHeadAttention, self).__init__()
        assert d_model % num_heads == 0
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x, mask=None):
        batch_size, seq_len, _ = x.size()
        
        # Linear projections
        Q = self.W_q(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_k(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_v(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        
        # Scaled dot-product attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        
        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        
        context = torch.matmul(attn, V)
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        
        output = self.W_o(context)
        return output


class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super(FeedForward, self).__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        self.relu = nn.ReLU()
        
    def forward(self, x):
        return self.linear2(self.dropout(self.relu(self.linear1(x))))


class TransformerEncoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super(TransformerEncoderLayer, self).__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.feed_forward = FeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x, mask=None):
        # Self attention
        attn_output = self.self_attn(x, mask)
        x = self.norm1(x + self.dropout(attn_output))
        
        # Feed forward
        ff_output = self.feed_forward(x)
        x = self.norm2(x + self.dropout(ff_output))
        
        return x


class TransformerEncoder(nn.Module):
    def __init__(self, d_model, d_ff, num_blocks, num_heads, max_len=5000, fc_dropout=0.1, attention_dropout=0.1):
        super(TransformerEncoder, self).__init__()
        self.d_model = d_model
        self.pos_encoding = PositionalEncoding(d_model, max_len)
        
        self.layers = nn.ModuleList([
            TransformerEncoderLayer(d_model, num_heads, d_ff, attention_dropout)
            for _ in range(num_blocks)
        ])
        
        self.dropout = nn.Dropout(fc_dropout)
        self.norm = nn.LayerNorm(d_model)
        
    def forward(self, x, mask=None):
        x = x * math.sqrt(self.d_model)  # Scale
        x = self.pos_encoding(x)
        x = self.dropout(x)
        
        for layer in self.layers:
            x = layer(x, mask)
            
        return self.norm(x)


class Attention(nn.Module):
    def __init__(self, hidden_size):
        super(Attention, self).__init__()
        self.hidden_size = hidden_size
        self.attention = nn.Linear(hidden_size, 1)
        
    def forward(self, x):
        # x shape: (batch, seq_len, hidden_size)
        attention_weights = F.softmax(self.attention(x).squeeze(-1), dim=-1)
        context = torch.sum(x * attention_weights.unsqueeze(-1), dim=1)
        return context, attention_weights


class SleepTransformer(nn.Module):
    def __init__(self, config):
        super(SleepTransformer, self).__init__()
        self.config = config
        
        # 特征提取层 - 适应 (batch, 38, 15000) 输入
        self.feature_extractor = nn.Sequential(
            nn.Conv1d(38, 64, kernel_size=32, stride=8, padding=16),  # 输出: (batch, 64, 1875)
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.1),
            
            nn.Conv1d(64, 128, kernel_size=16, stride=4, padding=8),   # 输出: (batch, 128, 469)
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.1),
            
            nn.Conv1d(128, 256, kernel_size=8, stride=2, padding=4),   # 输出: (batch, 256, 235)
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.1),
            
            nn.Conv1d(256, 512, kernel_size=4, stride=2, padding=2),   # 输出: (batch, 512, 118)
            nn.BatchNorm1d(512),
            nn.ReLU()
        )
        
        # 自适应池化，确保固定输出长度
        self.adaptive_pool = nn.AdaptiveAvgPool1d(128)  # 输出: (batch, 512, 128)
        
        # Frame-level Transformer
        self.frame_transformer = TransformerEncoder(
            d_model=512,
            d_ff=config.frm_d_ff,
            num_blocks=config.frm_num_blocks,
            num_heads=config.frm_num_heads,
            max_len=128,  # 匹配池化后的长度
            fc_dropout=config.frm_fc_dropout,
            attention_dropout=config.frm_attention_dropout
        )
        
        # Frame attention layer
        self.frame_attention = Attention(512)
        
        # Sequence-level Transformer
        self.seq_transformer = TransformerEncoder(
            d_model=512,
            d_ff=config.seq_d_ff,
            num_blocks=config.seq_num_blocks,
            num_heads=config.seq_num_heads,
            max_len=config.seq_maxlen,
            fc_dropout=config.seq_fc_dropout,
            attention_dropout=config.seq_attention_dropout
        )
        
        # Output layers
        self.fc1 = nn.Linear(512, config.fc_hidden_size)
        self.fc2 = nn.Linear(config.fc_hidden_size, config.fc_hidden_size)
        self.output = nn.Linear(config.fc_hidden_size, config.nclass)
        
        self.dropout = nn.Dropout(config.fc_dropout)
        self.relu = nn.ReLU()
        
    def forward(self, x):
        # x shape: (batch, 38, 15000)
        batch_size = x.size(0)
        
        # print(f"Input shape: {x.shape}")
        
        # 特征提取
        features = self.feature_extractor(x)
        # print(f"After feature extractor: {features.shape}")
        
        # 自适应池化到固定长度
        features = self.adaptive_pool(features)
        # print(f"After adaptive pooling: {features.shape}")
        
        # 转置维度: (batch, channels, seq_len) -> (batch, seq_len, channels)
        features = features.permute(0, 2, 1)
        # print(f"After permute: {features.shape}")
        
        # Frame-level Transformer
        frame_trans_out = self.frame_transformer(features)
        # print(f"After frame transformer: {frame_trans_out.shape}")
        
        # Frame attention
        attention_out, attention_weights = self.frame_attention(frame_trans_out)
        # print(f"After attention: {attention_out.shape}")
        
        # 添加序列维度
        seq_input = attention_out.unsqueeze(1)
        # print(f"Sequence input: {seq_input.shape}")
        
        # Sequence-level Transformer
        seq_trans_out = self.seq_transformer(seq_input)
        # print(f"After sequence transformer: {seq_trans_out.shape}")
        
        # 移除序列维度
        seq_trans_out = seq_trans_out.squeeze(1)
        # print(f"Final features: {seq_trans_out.shape}")
        
        # Output layers
        fc1_out = self.relu(self.fc1(seq_trans_out))
        fc1_out = self.dropout(fc1_out)
        
        fc2_out = self.relu(self.fc2(fc1_out))
        fc2_out = self.dropout(fc2_out)
        
        scores = self.output(fc2_out)
        # print(f"Output scores: {scores.shape}")
        
        return scores


class Config:
    def __init__(self):
        self.nclass = 5
        
        # Transformer parameters
        self.frm_d_ff = 1024
        self.frm_num_blocks = 2
        self.frm_num_heads = 8
        self.frm_fc_dropout = 0.1
        self.frm_attention_dropout = 0.1
        
        self.seq_d_ff = 1024
        self.seq_num_blocks = 2
        self.seq_num_heads = 8
        self.seq_maxlen = 20
        self.seq_fc_dropout = 0.1
        self.seq_attention_dropout = 0.1
        
        self.frame_attention_size = 64
        self.fc_hidden_size = 1024
        self.fc_dropout = 0.1


# 测试代码
if __name__ == "__main__":
    config = Config()
    model = SleepTransformer(config)
    
    # 测试输入 (batch_size, 38, 15000)
    test_input = torch.randn(16, 38, 15000)
    
    scores, attention_weights = model(test_input)
    
    print(f"\nFinal output shapes:")
    print(f"Scores shape: {scores.shape}")
    print(f"Attention weights shape: {attention_weights.shape}")