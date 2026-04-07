"""
Multi-Scale Attention Convolutional Neural Network (MSA-CNN) for EEG classification (sgoerttler).
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional

import torch
from torch import Tensor
import torch.nn as nn
import torch.nn.functional as F
# import sys
# from pathlib import Path

# 获取当前脚本的绝对路径（如 /path/to/project/model-pytorch/main.py）
# current_file = Path(__file__).resolve()

# # 向上两级找到项目根目录（/path/to/project）
# root_dir = current_file.parents[1]

# # 将根目录添加到 Python 搜索路径
# sys.path.append(str(root_dir))
# print("str(root_dir)",str(root_dir))




class PositionalEncoding(nn.Module):
    def __init__(self, embed_dim, max_len=375):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, embed_dim)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, embed_dim, 2).float() * (-torch.log(torch.tensor(10000.0)) / embed_dim))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        # print("pos")
        # print("x",x.shape)
        # print("self.pe[:, :x.size(1), :]",self.pe[:, :x.size(1), :].shape)
        return x + self.pe[:, :x.size(1), :]


class Dropout(nn.Module):
    def __init__(self, dropout_rate=0.2):
        super(Dropout, self).__init__()
        self.dropout = nn.Dropout(dropout_rate) if dropout_rate > 0 else nn.Identity()

    def forward(self, x):
        return self.dropout(x)


def activation(x, config=None):
    if config is None:
        return F.relu(x)
    elif config['activation_function'] == 'relu':
        return F.relu(x)
    elif config['activation_function'] == 'gelu':
        return F.gelu(x)
    elif config['activation_function'] == 'leaky_relu':
        return F.leaky_relu(x)


class ScalingLayer(nn.Module):
    def __init__(self, num_features, bias_on=True):
        super(ScalingLayer, self).__init__()
        # Initialize the diagonal elements as a parameter with random weights
        self.weights = nn.Parameter(torch.ones(num_features))

        # Initialize the bias (if needed)
        self.bias_on = bias_on
        if self.bias_on:
            self.bias = nn.Parameter(torch.zeros(num_features))

    def forward(self, x):
        x = torch.swapaxes(x, 2, 3)
        x = x * self.weights
        if self.bias_on:
            x = x + self.bias
        return torch.swapaxes(x, 2, 3)


class CustomTransformerEncoderLayer(nn.TransformerEncoderLayer):
    """Adjusted TransformerEncoderLayer to allow access to attention weights (sgoerttler)."""
    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1, batch_first=False, access_attention_weights=False, config=None):
        super(CustomTransformerEncoderLayer, self).__init__(d_model, nhead, dim_feedforward, dropout, batch_first=batch_first)
        self.access_attention_weights = access_attention_weights
        self.config = config

    def forward(
            self,
            src: Tensor,
            src_mask: Optional[Tensor] = None,
            src_key_padding_mask: Optional[Tensor] = None,
            is_causal: bool = False):
        r"""Pass the input through the encoder layer.

        Args:
            src: the sequence to the encoder layer (required).
            src_mask: the mask for the src sequence (optional).
            src_key_padding_mask: the mask for the src keys per batch (optional).
            is_causal: If specified, applies a causal mask as ``src mask``.
                Default: ``False``.
                Warning:
                ``is_causal`` provides a hint that ``src_mask`` is the
                causal mask. Providing incorrect hints can result in
                incorrect execution, including forward and backward
                compatibility.

        Shape:
            see the docs in :class:`~torch.nn.Transformer`.
        """
        if type(src) is tuple:
            return src
        src_key_padding_mask = F._canonical_mask(
            mask=src_key_padding_mask,
            mask_name="src_key_padding_mask",
            other_type=F._none_or_dtype(src_mask),
            other_name="src_mask",
            target_type=src.dtype
        )

        src_mask = F._canonical_mask(
            mask=src_mask,
            mask_name="src_mask",
            other_type=None,
            other_name="",
            target_type=src.dtype,
            check_other=False,
        )

        is_fastpath_enabled = torch.backends.mha.get_fastpath_enabled()

        # see Fig. 1 of https://arxiv.org/pdf/2002.04745v1.pdf
        why_not_sparsity_fast_path = ''
        if not is_fastpath_enabled:
            why_not_sparsity_fast_path = "torch.backends.mha.get_fastpath_enabled() was not True"
        elif not src.dim() == 3:
            why_not_sparsity_fast_path = f"input not batched; expected src.dim() of 3 but got {src.dim()}"
        elif self.training:
            why_not_sparsity_fast_path = "training is enabled"
        elif not self.self_attn.batch_first:
            why_not_sparsity_fast_path = "self_attn.batch_first was not True"
        elif self.self_attn.in_proj_bias is None:
            why_not_sparsity_fast_path = "self_attn was passed bias=False"
        elif not self.self_attn._qkv_same_embed_dim:
            why_not_sparsity_fast_path = "self_attn._qkv_same_embed_dim was not True"
        elif not self.activation_relu_or_gelu:
            why_not_sparsity_fast_path = "activation_relu_or_gelu was not True"
        elif not (self.norm1.eps == self.norm2.eps):
            why_not_sparsity_fast_path = "norm1.eps is not equal to norm2.eps"
        elif src.is_nested and (src_key_padding_mask is not None or src_mask is not None):
            why_not_sparsity_fast_path = "neither src_key_padding_mask nor src_mask are not supported with NestedTensor input"
        elif self.self_attn.num_heads % 2 == 1:
            why_not_sparsity_fast_path = "num_head is odd"
        elif torch.is_autocast_enabled():
            why_not_sparsity_fast_path = "autocast is enabled"
        if not why_not_sparsity_fast_path:
            tensor_args = (
                src,
                self.self_attn.in_proj_weight,
                self.self_attn.in_proj_bias,
                self.self_attn.out_proj.weight,
                self.self_attn.out_proj.bias,
                self.norm1.weight,
                self.norm1.bias,
                self.norm2.weight,
                self.norm2.bias,
                self.linear1.weight,
                self.linear1.bias,
                self.linear2.weight,
                self.linear2.bias,
            )

            # We have to use list comprehensions below because TorchScript does not support
            # generator expressions.
            _supported_device_type = ["cpu", "cuda", torch.utils.backend_registration._privateuse1_backend_name]
            if torch.overrides.has_torch_function(tensor_args):
                why_not_sparsity_fast_path = "some Tensor argument has_torch_function"
            elif not all((x.device.type in _supported_device_type) for x in tensor_args):
                why_not_sparsity_fast_path = ("some Tensor argument's device is neither one of "
                                              f"{_supported_device_type}")
            elif torch.is_grad_enabled() and any(x.requires_grad for x in tensor_args):
                why_not_sparsity_fast_path = ("grad is enabled and at least one of query or the "
                                              "input/output projection weights or biases requires_grad")

            if not why_not_sparsity_fast_path:
                merged_mask, mask_type = self.self_attn.merge_masks(src_mask, src_key_padding_mask, src)

                if self.access_attention_weights:
                    # Capture the query, key, and value before the attention is applied
                    query_w, key_w, value_w = self.self_attn.in_proj_weight.chunk(3)
                    query_b, key_b, value_b = self.self_attn.in_proj_bias.chunk(3)
                    query = src @ query_w.T + query_b
                    key = src @ key_w.T + key_b
                    qpp = query.reshape(src.shape[0], src.shape[1], self.config['num_heads'], self.config['embedding_dim'] // self.config['num_heads']).transpose(1, 2)
                    kpp = key.reshape(src.shape[0], src.shape[1], self.config['num_heads'], self.config['embedding_dim'] // self.config['num_heads']).transpose(1, 2)
                    attention_map = torch.nn.functional.softmax(qpp @ kpp.transpose(-1, -2) / np.sqrt(self.config['embedding_dim'] // self.config['num_heads']), dim=-1)
                    return src, attention_map
                else:
                    return torch._transformer_encoder_layer_fwd(
                        src,
                        self.self_attn.embed_dim,
                        self.self_attn.num_heads,
                        self.self_attn.in_proj_weight,
                        self.self_attn.in_proj_bias,
                        self.self_attn.out_proj.weight,
                        self.self_attn.out_proj.bias,
                        self.activation_relu_or_gelu == 2,
                        self.norm_first,
                        self.norm1.eps,
                        self.norm1.weight,
                        self.norm1.bias,
                        self.norm2.weight,
                        self.norm2.bias,
                        self.linear1.weight,
                        self.linear1.bias,
                        self.linear2.weight,
                        self.linear2.bias,
                        merged_mask,
                        mask_type,
                    )

        x = src
        if self.norm_first:
            x = x + self._sa_block(self.norm1(x), src_mask, src_key_padding_mask, is_causal=is_causal)
            x = x + self._ff_block(self.norm2(x))
        else:
            x = self.norm1(x + self._sa_block(x, src_mask, src_key_padding_mask, is_causal=is_causal))
            x = self.norm2(x + self._ff_block(x))

        return x

    # self-attention block
    def _sa_block(self, x: Tensor,
                  attn_mask: Optional[Tensor], key_padding_mask: Optional[Tensor], is_causal: bool = False) -> Tensor:
        x = self.self_attn(x, x, x,
                           attn_mask=attn_mask,
                           key_padding_mask=key_padding_mask,
                           need_weights=self.access_attention_weights, is_causal=is_causal)[0]
        return self.dropout1(x)


class MultiScaleConvolution(nn.Module):
    def __init__(self, num_filter_scales):
        super(MultiScaleConvolution, self).__init__()
        convs1 = []
        dropouts1 = []
        self.scale_indices = np.arange(4)
        self.out_channels_1 = 32 
        self.kernel_1 = 15

        # loop across scales
        for idx_scale, _ in enumerate(self.scale_indices):

            num_out_channels = sum(((np.arange(self.out_channels_1 * 4) // (
                    self.out_channels_1 * 4 / num_filter_scales)) == idx_scale).astype(int))
            conv1i = nn.Conv2d(1, num_out_channels, kernel_size=(1, self.kernel_1),
                                stride=(1, 1), padding='same')

            convs1.append(conv1i)
            dropouts1.append(Dropout(0.3))

        self.convs1 = nn.ModuleList(convs1)
        self.dropouts1 = nn.ModuleList(dropouts1)

    def forward(self, x):
        x_scales = []

        #print("x",x.shape)  ### (16,1,19,15000)

        for idx_scale, scale in enumerate(2 ** self.scale_indices):
            xi = x.clone()
            
            xi = F.avg_pool2d(xi, (1, scale))
            # print("scale",scale)  ### scale 1 
            # print("xi",xi.shape)  ### torch.Size([16, 1, 1, 3000])

            xi = self.convs1[idx_scale](xi)
            xi = activation(xi, None)
            # print("xi_",xi.shape)  ### torch.Size([16, 8, 1, 3000])
            xi = F.max_pool2d(xi, (1, 8 // scale))

            # if self.config['complementary_pooling'] == 'max':
            #     xi = F.max_pool2d(xi, (1, 8 // scale))
            # elif self.config['complementary_pooling'] == 'avg':
            #     xi = F.avg_pool2d(xi, (1, 8 // scale))
            # print("互补池化",xi.shape)  #torch.Size([16, 8, 1, 375])

            xi = self.dropouts1[idx_scale](xi)
            x_scales.append(xi)

        return torch.cat(x_scales, dim=1)


class ScaleIntegrationConvolution(nn.Module):
    def __init__(self, num_filter_scales):
        super(ScaleIntegrationConvolution, self).__init__()
        self.out_channels_1 = 32 
        self.num_channels = 23
        self.out_scales = 128
        self.kernel_scales = 5

        # if self.config.get('multimodal_msm_conv2', False):
        #     self.conv_scales = nn.Conv2d(self.num_channels,
        #                                  self.out_scales * self.num_channels,
        #                                  kernel_size=(num_filter_scales * self.out_channels_1,
        #                                               self.kernel_scales),
        #                                  stride=(1, self.kernel_scales),
        #                                  groups=self.num_channels)

        num_conv_scale_filters = 4 * self.out_channels_1
        self.conv_scales = nn.Conv2d(num_conv_scale_filters,
                                        self.out_scales,
                                        kernel_size=(1, self.kernel_scales),
                                        stride=(1, self.kernel_scales))
        self.dropout_scales = Dropout(0.3)

    def forward(self, x):
        
        x = self.conv_scales(x)
        x = activation(x, None)
        x = self.dropout_scales(x)
        
        return x


class MultiScaleModule(nn.Module):
    def __init__(self,):
        super(MultiScaleModule, self).__init__()
        self.num_filter_scales = 4   #### 多尺度卷积的数量
        self.multi_scale_convolution = MultiScaleConvolution(self.num_filter_scales)
        self.scale_integration_convolution = ScaleIntegrationConvolution(self.num_filter_scales)

    def forward(self, x):
        x = self.multi_scale_convolution(x)
        return self.scale_integration_convolution(x)


class SpatialConvolution(nn.Module):
    def __init__(self,):
        super(SpatialConvolution, self).__init__()
        self.out_scales = 128
        self.out_spatial = 512
        self.num_channels = 23
        self.kernel_spatial = 1

        self.conv_spatial = nn.Conv2d(self.out_scales, self.out_spatial,
                                      kernel_size=(self.num_channels, self.kernel_spatial),
                                      stride=(1, 1), padding='valid')
        """
        global spatial convolution with no temporal dimension is equivalent to a linear layer with flattened input:
        self.conv_spatial = nn.Linear(config['num_channels'] * config['out_scales'], config['out_spatial'])
        in forward function:
        x = x.flatten(start_dim=1, end_dim=2).swapaxes(1, 2)
        x = self.conv_spatial(x)
        x = activation(x, self.config)
        return x.swapaxes(1, 2)
        """

    def forward(self, x):
        # print("x_input",x.shape)
        # print("spatial_conv")
        x = self.conv_spatial(x)
        # print("x_output",x.shape)  
        x = activation(x, None)
        return x.squeeze(2)


class TemporalContextModule(nn.Module):
    def __init__(self, feature_dim, num_filter_scales):
        super(TemporalContextModule, self).__init__()
        num_heads = 4
        num_layers = 4
        embed_dim = 512
        dropout = 0.3

        # manually compute sequence length after spatial convolution
        # seq_length = config['length_time_series'] // (2 ** (num_filter_scales - 1)) - (
        #         config['kernel_scales'] - 1)

        # use linear layer to embed features, embedding is enabled if embedding dimension is above zero
        if embed_dim == 0:
            embed_dim = feature_dim
            self.embedding_flag = False
        else:
            self.embedding = nn.Linear(feature_dim, embed_dim)
            self.embedding_flag = True


        self.pos_encoder = PositionalEncoding(embed_dim, max_len=375)

        # use custom transformer encoder layer only if access to attention weights required
        # if config.get('access_attention_weights', False):
        #     encoder_layers = CustomTransformerEncoderLayer(d_model=embed_dim, nhead=num_heads, dim_feedforward=embed_dim*2,
        #                                                    dropout=dropout, batch_first=True,
        #                                                    access_attention_weights=True,
        #                                                    config=config)
        #else:
        encoder_layers = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=num_heads,
                                                    dim_feedforward=embed_dim * 2, dropout=dropout, batch_first=True)

        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_layers=num_layers, enable_nested_tensor=True)

    def forward(self, x):
        x = x.transpose(1, 2)  # (batch_size, seq_length, feature_dim)
        if self.embedding_flag:
            x = self.embedding(x)  # (batch_size, seq_length, embed_dim)
        # print("x",x.shape)
        x = self.pos_encoder(x)
        # print("x+pos",x.shape)

        # if self.config.get('access_attention_weights', False):
        #     return self.transformer_encoder(x)  # optional: return for analysis
        # else:
        x = self.transformer_encoder(x)
        # print("x",x.shape)

        return x.transpose(1, 2)


class Mean(nn.Module):
    """Wrapper for torch.mean for clarity."""
    def __init__(self, dim):
        super(Mean, self).__init__()
        self.dim = dim

    def forward(self, x):
        return torch.mean(x, dim=self.dim)


class MSA_CNN(nn.Module):
    def __init__(self,):
        super(MSA_CNN, self).__init__()
        # scaling layer
        self.scaling_layer = ScalingLayer(num_features=23, bias_on=True)

        # multi-scale module
        self.msm = MultiScaleModule()

        # spatial layer
        self.spatial_layer = SpatialConvolution()
        out_spatial_dim = 512

        # temporal context module
        self.tcm = TemporalContextModule(out_spatial_dim, self.msm.num_filter_scales)
        embedding_out_dim = 512

        # average across time
        self.time_average = Mean(dim=2)

        # fully connected layer and softmax
        self.fc = nn.Linear(embedding_out_dim, 4)
        self.softmax = nn.Softmax(dim=1)

    def forward(self, x,b):
        x = x.unsqueeze(1)
        ### 输入缩放----线性缩放+偏置，无归一化。（复杂度：低）。BN、LN：复杂度高
        x = self.scaling_layer(x)           
        ### 多尺度模块 ---- 多尺度卷积+ 互补池化 (1conv,2conv,4conv,8conv) (8pool,4pool,2pool,1pool) 
        x = self.msm(x)
        # print("msm_x",x.shape)
        x = self.spatial_layer(x)
        # print("spatial_x",x.shape)
        x = self.tcm(x)
        # print("tcm_x",x.shape)
        x = self.time_average(x)
        # print("time_average",x.shape)
        x = self.fc(x)
        return x


if __name__ == '__main__':
    import torch
    import torchvision

    # from thop import profile

    # from thop import clever_format

    dummy_waves = torch.randn(16,23, 15000, device='cpu')
    model = MSA_CNN()
    x = model(dummy_waves,b=0)
