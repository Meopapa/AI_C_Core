# from visualizer import get_local
import torch
import torch.nn as nn
from spikingjelly.clock_driven.neuron import MultiStepParametricLIFNode, MultiStepLIFNode
from spikingjelly.clock_driven import layer
from timm.models.layers import to_2tuple, trunc_normal_, DropPath
from timm.models.registry import register_model
from timm.models.vision_transformer import _cfg
from einops.layers.torch import Rearrange
import torch.nn.functional as F
from functools import partial

from util.factory import Decoder
from spikingjelly.clock_driven import functional

__all__ = ['SpiLiFormer_10_768',]

class MLP(nn.Module):
    """
    Khối Spiking MLP (tương đương Feed-Forward Network trong Transformer truyền thống).
    Thay vì dùng (Linear -> GELU -> Linear), SNN dùng chuỗi (Conv2d 1x1 -> BatchNorm2d -> LIF) x 2:
      - Conv2d(kernel_size=1) đóng vai trò như lớp Fully Connected chiếu dọc theo chiều kênh C
        tại từng điểm không gian (H, W) mà không cần permute chiều kênh xuống cuối.
      - BatchNorm2d ổn định phân phối dòng điện đầu vào (và có thể gộp chung với Conv2d khi suy luận).
      - MultiStepLIFNode thay thế hàm kích hoạt phi tuyến, tích hợp điện thế qua T bước thời gian
        để phát chuỗi xung nhị phân {0, 1}.
    """
    def __init__(self, in_features, hidden_features=None, out_features=None, drop=0.):
        super().__init__()
        # Nếu không chỉ định out_features / hidden_features thì mặc định giữ bằng in_features.
        # (Trong Transformer Block, hidden_features thường được truyền vào là int(dim * mlp_ratio), tức 4 * C,
        #  còn out_features = None -> giữ bằng C để cộng khớp với nhánh tắt Residual: x = x + self.mlp(x)).
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features

        # --- Tầng 1: Mở rộng số kênh đặc trưng (C_in -> C_hidden) ---
        # self.fc1 = linear_unit(in_features, hidden_features)
        # Conv2d 1x1 (stride=1, padding=0, bias=True): tổ hợp tuyến tính in_features kênh thành hidden_features kênh
        self.fc1_conv = nn.Conv2d(in_features, hidden_features, kernel_size=1, stride=1)
        # Chuẩn hóa theo kênh trên tensor 4D [T*B, hidden_features, H, W]
        self.fc1_bn = nn.BatchNorm2d(hidden_features)
        # Nơ-ron xung LIF đa bước thời gian:
        #   - tau=2.0: hằng số thời gian rò rỉ điện thế màng (decay)
        #   - detach_reset=True: ngắt gradient qua phép reset điện thế khi huấn luyện (surrogate gradient)
        #   - backend='cupy': chạy kernel tăng tốc trên GPU (yêu cầu tensor đầu vào contiguous, 5D [T, ...])
        self.fc1_lif = MultiStepLIFNode(tau=2.0, detach_reset=True, backend='cupy')

        # --- Tầng 2: Thu hẹp số kênh về kích thước đầu ra (C_hidden -> C_out) ---
        # self.fc2 = linear_unit(hidden_features, out_features)
        self.fc2_conv = nn.Conv2d(hidden_features, out_features, kernel_size=1, stride=1)
        self.fc2_bn = nn.BatchNorm2d(out_features)
        self.fc2_lif = MultiStepLIFNode(tau=2.0, detach_reset=True, backend='cupy')
        # self.drop = nn.Dropout(0.1)

        # Lưu lại số kênh ẩn và kênh đầu ra để dùng khi reshape trong forward()
        self.c_hidden = hidden_features
        self.c_output = out_features

    def forward(self, x):
        # Đầu vào x là tensor xung 5D:
        #   T: số bước thời gian mô phỏng (time steps)
        #   B: kích thước lô (batch size)
        #   C: số kênh đầu vào (in_features)
        #   W, H: kích thước không gian 2D của feature map (lưu ý thứ tự thực tế truyền từ Block là H, W)
        T,B,C,W,H = x.shape

        # [Bước 1 - Tầng fc1]
        # 1.1. x.flatten(0, 1): gộp T và B -> [T*B, C, W, H] vì Conv2d/BatchNorm2d chỉ nhận tensor 4D
        #      (phép chiếu không gian 1x1 độc lập giữa các thời điểm nên tính song song cả T*B cùng lúc).
        # 1.2. fc1_conv: chiếu kênh C -> c_hidden, shape trở thành [T*B, c_hidden, W, H].
        x = self.fc1_conv(x.flatten(0,1))
        # 1.3. fc1_bn chuẩn hóa trên 4D, sau đó reshape tách lại trục thời gian T để về 5D [T, B, c_hidden, W, H].
        #      .contiguous() đảm bảo dữ liệu nằm liên tiếp trong bộ nhớ cho backend 'cupy' của LIF.
        x = self.fc1_bn(x).reshape(T,B,self.c_hidden,W,H).contiguous()
        # 1.4. fc1_lif: chạy động lực học LIF tuần tự theo chiều T (t = 0..T-1), xuất xung {0, 1} shape [T, B, c_hidden, W, H].
        x = self.fc1_lif(x)

        # [Bước 2 - Tầng fc2]
        # 2.1. Gộp lại T và B -> [T*B, c_hidden, W, H], rồi qua fc2_conv chiếu kênh c_hidden -> c_output.
        x = self.fc2_conv(x.flatten(0,1))
        # 2.2. Chuẩn hóa fc2_bn và khôi phục lại tensor 5D [T, B, C, W, H].
        #      (Lưu ý: code gốc viết C thay vì self.c_output vì trong Transformer Block mặc định c_output == C).
        x = self.fc2_bn(x).reshape(T,B,C,W,H).contiguous()
        # 2.3. Đưa qua nơ-ron xung fc2_lif tạo chuỗi xung đầu ra cuối cùng [T, B, C, W, H].
        x = self.fc2_lif(x)
        return x

class FF_LiDiff_Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0., sr_ratio=1):
        super().__init__()
        assert dim % num_heads == 0, f"dim {dim} should be divided by num_heads {num_heads}."

        self.dim = dim
        self.num_heads = num_heads

        self.q_conv = nn.Conv1d(dim, dim, kernel_size=1, stride=1, bias=False)
        self.q_bn = nn.BatchNorm1d(dim)
        self.q_lif = MultiStepLIFNode(tau=2.0, detach_reset=True, backend='cupy')

        self.k_conv = nn.Conv1d(dim, dim, kernel_size=1, stride=1, bias=False)
        self.k_bn = nn.BatchNorm1d(dim)
        self.k_lif = MultiStepLIFNode(tau=2.0, detach_reset=True, backend='cupy')

        self.attn_lif = MultiStepLIFNode(tau=2.0, v_threshold=0.5, detach_reset=True, backend='cupy')

        self.proj_conv = nn.Conv1d(dim, dim, kernel_size=1, stride=1)
        self.proj_bn = nn.BatchNorm1d(dim)
        self.proj_lif = MultiStepLIFNode(tau=2.0, detach_reset=True, backend='cupy')

    def forward(self, x):
        T, B, C, H, W = x.shape

        x = x.flatten(3)
        T, B, C, N = x.shape
        x_for_qkv = x.flatten(0, 1)

        q_conv_out = self.q_conv(x_for_qkv)
        q_conv_out = self.q_bn(q_conv_out).reshape(T, B, C, N)
        q_conv_out = self.q_lif(q_conv_out)
        q = q_conv_out.unsqueeze(2).reshape(T, B, 2 * self.num_heads, C // self.num_heads // 2, N)

        k_conv_out = self.k_conv(x_for_qkv)
        k_conv_out = self.k_bn(k_conv_out).reshape(T, B, C, N)
        k_conv_out = self.k_lif(k_conv_out)
        k = k_conv_out.unsqueeze(2).reshape(T, B, self.num_heads, C // self.num_heads, N)

        q = q.reshape(T, B, 2, self.num_heads, C // self.num_heads // 2, N).contiguous()
        q_1, q_2 = torch.sum(q[:, :, 0], dim = 3, keepdim = True), torch.sum(q[:, :, 1], dim = 3, keepdim = True)
        attn = q_1 - q_2
        attn = self.attn_lif(attn)

        x = torch.mul(attn, k)

        x = x.flatten(2, 3)
        x = self.proj_bn(self.proj_conv(x.flatten(0, 1))).reshape(T, B, C, H, W)
        x = self.proj_lif(x)
        return x


class FB_LiDiff_Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0., sr_ratio=1):
        super().__init__()
        assert dim % num_heads == 0, f"dim {dim} should be divided by num_heads {num_heads}."
        self.dim = dim
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = 0.125
        self.q_conv = nn.Conv1d(dim, dim, kernel_size=1, stride=1,bias=False)
        self.q_bn = nn.BatchNorm1d(dim)
        self.q_lif = MultiStepLIFNode(tau=2.0, detach_reset=True, backend='cupy')

        self.k_conv = nn.Conv1d(dim, dim, kernel_size=1, stride=1,bias=False)
        self.k_bn = nn.BatchNorm1d(dim)
        self.k_lif = MultiStepLIFNode(tau=2.0, detach_reset=True, backend='cupy')

        self.v_conv = nn.Conv1d(dim, dim, kernel_size=1, stride=1,bias=False)
        self.v_bn = nn.BatchNorm1d(dim)
        self.v_lif = MultiStepLIFNode(tau=2.0, detach_reset=True, backend='cupy')
        self.attn_lif = MultiStepLIFNode(tau=2.0, v_threshold=0.5, detach_reset=True, backend='cupy')

        self.proj_conv = nn.Conv1d(dim, dim, kernel_size=1, stride=1)
        self.proj_bn = nn.BatchNorm1d(dim)
        self.proj_lif = MultiStepLIFNode(tau=2.0, detach_reset=True, backend='cupy')

        self.qkv_mp = nn.MaxPool1d(4)

    def forward(self, x, feedback=None):
        T, B, C, H, W = x.shape

        x = x.flatten(3)
        T, B, C, N = x.shape
        x_for_qkv = x.flatten(0, 1)
        x_feat = x
        q_conv_out = self.q_conv(x_for_qkv)
        q_conv_out = self.q_bn(q_conv_out).reshape(T,B,C,N).contiguous()
        q_conv_out = self.q_lif(q_conv_out)
        q = q_conv_out.transpose(-1, -2).reshape(T, B, N, self.num_heads, C//self.num_heads).permute(0, 1, 3, 2, 4).contiguous()

        k_conv_out = self.k_conv(x_for_qkv)
        k_conv_out = self.k_bn(k_conv_out).reshape(T,B,C,N).contiguous()
        k_conv_out = self.k_lif(k_conv_out)
        k = k_conv_out.transpose(-1, -2).reshape(T, B, N, self.num_heads, C//self.num_heads).permute(0, 1, 3, 2, 4).contiguous()

        v_conv_out = self.v_conv(x_for_qkv)
        if feedback is not None:
            fb = self.v_conv(feedback.flatten(0, 1).transpose(-1, -2).contiguous())
            v_conv_out = v_conv_out + fb
        v_conv_out = self.v_bn(v_conv_out).reshape(T,B,C,N).contiguous()
        v_conv_out = self.v_lif(v_conv_out)
        v = v_conv_out.transpose(-1, -2).reshape(T, B, N, self.num_heads, C//self.num_heads).permute(0, 1, 3, 2, 4).contiguous()

        x = k.transpose(-2,-1) @ v
        x = (q @ x) * self.scale

        x = x.transpose(3, 4).reshape(T, B, C, N).contiguous()
        x = self.attn_lif(x)
        x = x.flatten(0,1)
        x = self.proj_lif(self.proj_bn(self.proj_conv(x))).reshape(T,B,C,W,H)

        return x

class FF_LiDiff_Transformer(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop=0., attn_drop=0.,
                 drop_path=0., norm_layer=nn.LayerNorm, sr_ratio=1):
        super().__init__()
        self.tssa = FF_LiDiff_Attention(dim, num_heads)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = MLP(in_features= dim, hidden_features=mlp_hidden_dim, drop=drop)

    def forward(self, x):

        x = x + self.tssa(x)
        x = x + self.mlp(x)

        return x


class FB_LiDiff_Transformer(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop=0., attn_drop=0.,
                 drop_path=0.0,  # 2024/11/21
                 norm_layer=nn.LayerNorm, sr_ratio=1):
        super().__init__()
        self.attn = FB_LiDiff_Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale,
                              attn_drop=attn_drop, proj_drop=drop, sr_ratio=sr_ratio)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = MLP(in_features=dim, hidden_features=mlp_hidden_dim, drop=drop)


    def forward(self, x, feedback=None):

        x = x + self.attn(x, feedback=feedback)
        x = x + self.mlp(x)

        return x


class PatchEmbedInit(nn.Module):
    def __init__(self, img_size_h=128, img_size_w=128, patch_size=4, in_channels=2, embed_dims=256):
        super().__init__()
        self.image_size = [img_size_h, img_size_w]      # 图片大小
        patch_size = to_2tuple(patch_size)              # （16， 1）
        self.patch_size = patch_size
        self.C = in_channels
        self.H, self.W = self.image_size[0] // patch_size[0], self.image_size[1] // patch_size[1]
        self.num_patches = self.H * self.W
        # Downsampling + Res 0
        self.proj_conv = nn.Conv2d(in_channels, embed_dims // 2, kernel_size=3, stride=1, padding=1, bias=False)
        self.proj_bn = nn.BatchNorm2d(embed_dims // 2)
        self.proj_maxpool = torch.nn.MaxPool2d(kernel_size=3, stride=2, padding=1, dilation=1, ceil_mode=False)
        self.proj_lif = MultiStepLIFNode(tau=2.0, detach_reset=True, backend='cupy')

        self.proj1_conv = nn.Conv2d(embed_dims // 2, embed_dims, kernel_size=3, stride=1, padding=1, bias=False)
        self.proj1_bn = nn.BatchNorm2d(embed_dims)
        self.proj1_maxpool = torch.nn.MaxPool2d(kernel_size=3, stride=2, padding=1, dilation=1, ceil_mode=False)
        self.proj1_lif = MultiStepLIFNode(tau=2.0, detach_reset=True, backend='cupy')

        self.proj2_conv = nn.Conv2d(embed_dims, embed_dims, kernel_size=3, stride=1, padding=1, bias=False)
        self.proj2_bn = nn.BatchNorm2d(embed_dims)
        self.proj2_lif = MultiStepLIFNode(tau=2.0, detach_reset=True, backend='cupy')

        self.proj_res_conv = nn.Conv2d(embed_dims // 2, embed_dims, kernel_size=1, stride=2, padding=0, bias=False)
        self.proj_res_bn = nn.BatchNorm2d(embed_dims)
        self.proj_res_lif = MultiStepLIFNode(tau=2.0, detach_reset=True, backend='cupy')


    def forward(self, x):
        T, B, C, H, W = x.shape
        # Downsampling + Res
        x = self.proj_conv(x.flatten(0, 1))
        x = self.proj_bn(x)
        x = self.proj_maxpool(x).reshape(T, B, -1, H//2, W//2).contiguous()
        x = self.proj_lif(x).flatten(0, 1).contiguous()

        x_feat = x
        x = self.proj1_conv(x)
        x = self.proj1_bn(x)
        x = self.proj1_maxpool(x).reshape(T, B, -1, H // 4, W // 4).contiguous()
        x = self.proj1_lif(x).flatten(0, 1).contiguous()

        x = self.proj2_conv(x)
        x = self.proj2_bn(x).reshape(T, B, -1, H//4, W//4).contiguous()
        x = self.proj2_lif(x)

        x_feat = self.proj_res_conv(x_feat)
        x_feat = self.proj_res_bn(x_feat).reshape(T, B, -1, H//4, W//4).contiguous()
        x_feat = self.proj_res_lif(x_feat)

        x = x + x_feat # shortcut

        return x

class PatchEmbeddingStage(nn.Module):
    def __init__(self, img_size_h=128, img_size_w=128, patch_size=4, in_channels=2, embed_dims=256):
        super().__init__()
        self.image_size = [img_size_h, img_size_w]
        patch_size = to_2tuple(patch_size)
        self.patch_size = patch_size
        self.C = in_channels
        self.H, self.W = self.image_size[0] // patch_size[0], self.image_size[1] // patch_size[1]
        self.num_patches = self.H * self.W

        self.proj3_conv = nn.Conv2d(embed_dims//2, embed_dims, kernel_size=3, stride=1, padding=1, bias=False)
        self.proj3_bn = nn.BatchNorm2d(embed_dims)
        self.proj3_maxpool = torch.nn.MaxPool2d(kernel_size=3, stride=2, padding=1, dilation=1, ceil_mode=False)
        self.proj3_lif = MultiStepLIFNode(tau=2.0, detach_reset=True, backend='cupy')

        self.proj4_conv = nn.Conv2d(embed_dims, embed_dims, kernel_size=3, stride=1, padding=1, bias=False)
        self.proj4_bn = nn.BatchNorm2d(embed_dims)
        self.proj4_lif = MultiStepLIFNode(tau=2.0, detach_reset=True, backend='cupy')

        self.proj_res_conv = nn.Conv2d(embed_dims//2, embed_dims, kernel_size=1, stride=2, padding=0, bias=False)
        self.proj_res_bn = nn.BatchNorm2d(embed_dims)
        self.proj_res_lif = MultiStepLIFNode(tau=2.0, detach_reset=True, backend='cupy')

    def forward(self, x):
        T, B, C, H, W = x.shape
        # Downsampling + Res

        x = x.flatten(0, 1).contiguous()
        x_feat = x

        x = self.proj3_conv(x)
        x = self.proj3_bn(x)
        x = self.proj3_maxpool(x).reshape(T, B, -1, H//2, W//2).contiguous()
        x = self.proj3_lif(x).flatten(0, 1).contiguous()

        x = self.proj4_conv(x)
        x = self.proj4_bn(x).reshape(T, B, -1, H//2, W//2).contiguous()
        x = self.proj4_lif(x)

        x_feat = self.proj_res_conv(x_feat)
        x_feat = self.proj_res_bn(x_feat).reshape(T, B, -1, H//2, W//2).contiguous()
        x_feat = self.proj_res_lif(x_feat)

        x = x + x_feat # shortcut

        return x

class Spike_Lateral_Transformer(nn.Module):
    def __init__(self,
                 T=4,
                 img_size_h=128, img_size_w=128, patch_size=16, in_channels=2, num_classes=11,
                 embed_dims=[64, 128, 256], num_heads=[1, 2, 4], mlp_ratios=[4, 4, 4], qkv_bias=False, qk_scale=None,
                 drop_rate=0., attn_drop_rate=0., drop_path_rate=0., norm_layer=nn.LayerNorm,
                 depths=[6, 8, 6], sr_ratios=[8, 4, 2], 
                 ):
        
        super().__init__()
        self.num_classes = num_classes
        self.depths = depths
        self.T = T
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depths)]  # stochastic depth decay rule

        patch_embed1 = PatchEmbedInit(img_size_h=img_size_h,
                                 img_size_w=img_size_w,
                                 patch_size=patch_size,
                                 in_channels=in_channels,
                                 embed_dims=embed_dims // 4)

        stage1 = nn.ModuleList([FF_LiDiff_Transformer(
            dim=embed_dims // 4, num_heads=num_heads, mlp_ratio=mlp_ratios, qkv_bias=qkv_bias,
            qk_scale=qk_scale, drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[j],
            norm_layer=norm_layer, sr_ratio=sr_ratios)
            for j in range(1)])

        patch_embed2 = PatchEmbeddingStage(img_size_h=img_size_h,
                                       img_size_w=img_size_w,
                                       patch_size=patch_size,
                                       in_channels=in_channels,
                                       embed_dims=embed_dims // 2)

        stage2 = nn.ModuleList([FF_LiDiff_Transformer(
            dim=embed_dims // 2, num_heads=num_heads, mlp_ratio=mlp_ratios, qkv_bias=qkv_bias,
            qk_scale=qk_scale, drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[j],
            norm_layer=norm_layer, sr_ratio=sr_ratios)
            for j in range(2)])

        patch_embed3 = PatchEmbeddingStage(img_size_h=img_size_h,
                                       img_size_w=img_size_w,
                                       patch_size=patch_size,
                                       in_channels=in_channels,
                                       embed_dims=embed_dims)

        stage3 = nn.ModuleList([FB_LiDiff_Transformer(
            dim=embed_dims, num_heads=num_heads, mlp_ratio=mlp_ratios, qkv_bias=qkv_bias,
            qk_scale=qk_scale, drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[j],
            norm_layer=norm_layer, sr_ratio=sr_ratios)
            for j in range(depths - 3)])

        setattr(self, f"patch_embed1", patch_embed1)
        setattr(self, f"patch_embed2", patch_embed2)
        setattr(self, f"patch_embed3", patch_embed3)
        setattr(self, f"stage1", stage1)
        setattr(self, f"stage2", stage2)
        setattr(self, f"stage3", stage3)

        self.head = nn.Linear(embed_dims, num_classes) if num_classes > 0 else nn.Identity()
        
        self.prompt = nn.Parameter(torch.randn(embed_dims),requires_grad=True)
        self.prompt_2 = nn.Parameter(torch.randn(embed_dims),requires_grad=True)
        self.decoder = nn.ModuleList([nn.ModuleList([Decoder(embed_dims, embed_dims, self.T) for _ in range(depths -3)])])
        self.aug = 1

        self.apply(self._init_weights)

    @torch.jit.ignore
    def _get_pos_embed(self, pos_embed, patch_embed3, H, W):
        if H * W == self.patch_embed3.num_patches:
            return pos_embed
        else:
            return F.interpolate(
                pos_embed.reshape(1, patch_embed3.H, patch_embed3.W, -1).permute(0, 3, 1, 2),
                size=(H, W), mode="bilinear").reshape(1, -1, H * W).permute(0, 2, 1)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def feedback(self, x):
        T,B,C,N = x.shape
    
        fb = []
        x = x.transpose(-1,-2) # T B N C

        cos_sim = F.normalize(x,dim=-1) @ F.normalize(self.prompt[None, ..., None],dim=1) 
        cos_sim_2 = F.normalize(x,dim=-1) @ F.normalize(self.prompt_2[None, ..., None],dim=1)
      
        mask = cos_sim.clamp(0,1)
        mask_2 = cos_sim_2.clamp(0,1) 

        x = (x * mask - x * mask_2) * self.aug
        
        x = x.flatten(0,1)      # TB N C

        for module_list in self.decoder:
            for module in module_list:
                x = module(x) 
                _, new_N, new_C = x.shape
                fb.append(x.reshape(T, B, new_N, new_C))
        return fb



    def forward_features(self, x, second_forward=None):
        
        stage1 = getattr(self, f"stage1")
        stage2 = getattr(self, f"stage2")
        stage3 = getattr(self, f"stage3")
        patch_embed1 = getattr(self, f"patch_embed1")
        patch_embed2 = getattr(self, f"patch_embed2")
        patch_embed3 = getattr(self, f"patch_embed3")

        if second_forward is None:

            x = patch_embed1(x)
            
            for i, blk in enumerate(stage1):
                x = blk(x)
            x = patch_embed2(x)
            
            for i, blk in enumerate(stage2):
                x = blk(x)

            x = patch_embed3(x)
            
            tmp = x
            for i, blk in enumerate(stage3):
                x = blk(x)
            
            return x, tmp

        else:
            for i, blk in enumerate(stage3):
                x = blk(x,second_forward[i]) if second_forward is not None else blk(x)
            return x 
            

    def forward(self, x, second_forward=None):
        #frist time feedforward
        if second_forward is None:
            T = self.T
            x = (x.unsqueeze(0)).repeat(T, 1, 1, 1, 1)
            x_feedback, tmp = self.forward_features(x, second_forward=None)
            
            x_feedback = x_feedback.flatten(3) # T, B, C, N
            fb = self.feedback(x_feedback)
        
            x = x_feedback
            x = x.mean(3)

            x = self.head(x.mean(0)) 
            return x, fb, tmp
        
        #second time feedforward
        else:
            x= self.forward_features(x, second_forward=second_forward)
            x = x.flatten(3).mean(3)
            x = self.head(x.mean(0)) 
            return x

            

@register_model
def SpiLiFormer_10_768(T=1, finetune = None,**kwargs):
    model = Spike_Lateral_Transformer(
        T=T,
        img_size_h=224, img_size_w=224,
        patch_size=16, embed_dims=768, num_heads=12, mlp_ratios=4,
        in_channels=3, num_classes=1000, qkv_bias=False,
        norm_layer=partial(nn.LayerNorm, eps=1e-6), depths=10, sr_ratios=1,
        **kwargs
    )

    if finetune is not None:
        
        checkpoint = torch.load(finetune)
        pretrain_dict = checkpoint['model']
        model_dict = model.state_dict()

        pretrain_dict = {k:v for k,v in pretrain_dict.items() if k in model_dict and k != 'head.weight' and k != 'head.bias'}
        backbone_dict = {k:v for k,v in model_dict.items() if k not in pretrain_dict}


        model_dict.update(pretrain_dict)

        model.load_state_dict(model_dict)

        for name,param in model.named_parameters():
            if name in pretrain_dict  :
                
                print(f"{name} loaded from pretrained model")
                # param.requires_grad = False
              
            if name in backbone_dict:
                print(f"{name} can be trained")
                continue
        return model
    
    return model