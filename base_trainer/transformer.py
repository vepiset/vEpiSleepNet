import timm
import torch
import torch.nn as nn
import torchaudio

from timm.models.vision_transformer import VisionTransformer, Block, ParallelScalingBlock
import torch.nn.functional as F

wave_transform = torchaudio.transforms.Spectrogram(n_fft=256, hop_length=16, power=1, pad_mode='reflect')

class Encoder(nn.Module):
    def __init__(self, embed_dim=768):
        super().__init__()

        Nblocks = 1
        self.blocks = nn.Sequential(*[
            ParallelScalingBlock(dim=embed_dim,
                                 num_heads=8,
                                 mlp_ratio=4,
                                 qk_norm=True,
                                 drop_path=0.2,
                                 init_values=1e-5)

            for i in range(Nblocks)])
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.zeros_(module.bias)
            torch.nn.init.ones_(module.weight)

    def forward(self, hidden_states):

        hidden_states = self.blocks(hidden_states)
        outputs = hidden_states
        return outputs


class CNNEmbedding(nn.Module):
    def __init__(self, embed_dim=768):
        super().__init__()
        self.model = timm.create_model('efficientnet_b0.ra4_e3600_r224_in1k',
                                       pretrained=True,
                                       in_chans=1,
                                       features_only=True)
        # self.reduce_head = nn.Conv1d(320,
        #                              embed_dim,
        #                              kernel_size=5,
        #                              stride=1,
        #                              padding=2,
        #                              bias=True)
        
        self.reduce_head = nn.Sequential(nn.Conv1d(320, 768, kernel_size=3, padding=2, dilation=1), 
                                   nn.SELU(), nn.AlphaDropout(p=0.05), 
                                   nn.Conv1d(768, 768, kernel_size=3, padding=2, dilation=2), 
                                   nn.SELU(), nn.AlphaDropout(p=0.05),  
                                   nn.Conv1d(768, 768, kernel_size=3, padding=2, dilation=3), 
                                   nn.SELU(), nn.AlphaDropout(p=0.05))

    def forward(self, x):
        bs = x.size(0)
        x = x/32
        x = x[:,None,...]
        #print("x",x.shape) #[32, 8, 129, 938]
        # # 可能需要填充到EfficientNet期望的尺寸
        # # EfficientNet B0通常期望224的倍数，我们可以填充到768×768
        # reshaped_tensor = x.view(bs, 1, 19, 600, 25)
        # reshaped_and_permuted_tensor = reshaped_tensor.permute(0, 1, 2, 4, 3)
        # x = reshaped_and_permuted_tensor.reshape(bs, 1, 19 * 25, 600)
        # # 填充到768x768: 高度方向填充8（上下各4），宽度方向填充18（左右各9）
        # x = F.pad(x, (4,4,2,3),mode='constant')  # (left, right, top, bottom)
        xs = self.model(x)
        x = xs[-1][:, :, 0, :]  # 取空间维度的第一个位置
        x = self.reduce_head(x)
        return x


class Net(nn.Module):
    def __init__(self,
                 embed_dim=768,
                 embed_len=469):
        super().__init__()

        self.cnn_embedding = CNNEmbedding(embed_dim)

        self.pos_emb = nn.Parameter(torch.randn(1, embed_len + 1, embed_dim) * .02)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))

        self.transformer = Encoder(embed_dim)

        self.last_norm=nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, out_features=5, bias=True)
        self.dropout = nn.Dropout(p=0.5)

        self.init_weights()
    def init_weights(self):

        nn.init.trunc_normal_(self.pos_emb, std=.02)
        nn.init.normal_(self.cls_token, std=1e-6)
    def _pos_embed(self, x):
        cls_token = self.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat([cls_token, x], dim=1)
        x = x + self.pos_emb
        return x

    def forward(self, x):
        bs = x.size(0)
        x = self.cnn_embedding(x)

        # switch to BxTxC
        x = x.transpose(1, 2)
        
        # do cls and position embedding
        x = self._pos_embed(x)
        
        # transformer blocks
        x = self.transformer(x)

        y = x[:, 0, :]
        # y = torch.mean(x, dim=1)
        y = self.last_norm(y)
        y=self.dropout(y)
        logits = self.head(y)
        return logits


if __name__ == '__main__':
    import torch
    import torchvision

    # from thop import profile

    # from thop import clever_format

    dummy_waves = torch.randn(32, 38, 15000, device='cpu')
    model = Net()
    x = model(dummy_waves)
    # model.eval()
    # # x = model( dummy_waves)
    # for n, p in model.named_parameters():
    #     print(n)

    # torch.onnx.export(model,  # 要转换的模型
    #                   dummy_waves,  # 示例输入张量
    #                   "model.onnx",  # 输出文件名
    #                   export_params=True,  # 也导出模型参数
    #                   opset_version=14,  # ONNX 操作集版本
    #                   do_constant_folding=True,  # 是否执行常量折叠优化
    #                   input_names=['input'],  # 输入节点名称
    #                   output_names=['output'],  # 输出节点名称
    #                   )

    # # x = model( dummy_waves)
    # macs, params = profile(model, inputs=[dummy_waves])
    # macs, params = clever_format([macs, params], "%.3f")

    # print(macs, params)
