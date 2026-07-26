import torch
import torch.nn as nn
import torch.nn.functional as F
import numbers
from einops import rearrange

##########################################################################
## Utility Functions for LayerNorm
def to_3d(x):
    return rearrange(x, 'b c h w -> b (h w) c')

def to_4d(x, h, w):
    return rearrange(x, 'b (h w) c -> b c h w', h=h, w=w)

class BiasFree_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(BiasFree_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        self.weight = nn.Parameter(torch.ones(normalized_shape))

    def forward(self, x):
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return x / torch.sqrt(sigma + 1e-5) * self.weight

class WithBias_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(WithBias_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))

    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(sigma + 1e-5) * self.weight + self.bias

class LayerNorm(nn.Module):
    def __init__(self, dim, LayerNorm_type):
        super(LayerNorm, self).__init__()
        if LayerNorm_type == 'BiasFree':
            self.body = BiasFree_LayerNorm(dim)
        else:
            self.body = WithBias_LayerNorm(dim)

    def forward(self, x):
        h, w = x.shape[-2:]
        return to_4d(self.body(to_3d(x)), h, w)

##########################################################################
## UPDATED: MSB Extraction Logic (Bit 7 OR 6 OR 5)
##########################################################################
def extract_msb_mask(img):
    """
    Mask is 1 if Bit 7 OR Bit 6 OR Bit 5 is 1.
    Values >= 32 (Binary 00100000) will trigger a 1.
    """
    if img.shape[1] == 3:
        # Standard luminance grayscale conversion
        img_gray = 0.299 * img[:, 0:1, :, :] + 0.587 * img[:, 1:2, :, :] + 0.114 * img[:, 2:3, :, :]
    else:
        img_gray = img
    
    # Scale to uint8 range [0, 255]
    img_uint8 = (img_gray * 255).clamp(0, 255).to(torch.uint8)
    
    # 0xE0 is binary 11100000 (Bits 7, 6, and 5)
    msb_mask = ((img_uint8 & 0xE0) > 0).float()
    
    return msb_mask # (B, 1, H, W)

##########################################################################
## Core Components: SEBlock, Attention, FeedForward
##########################################################################
class SEBlock(nn.Module):
    def __init__(self, channels, reduction=4):
        super(SEBlock, self).__init__()
        self.squeeze = nn.AdaptiveAvgPool2d(1)
        self.excitation = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.squeeze(x).view(b, c)
        y = self.excitation(y).view(b, c, 1, 1)
        return x * y

class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, bias=False):
        super(DepthwiseSeparableConv, self).__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size=kernel_size, 
                                   padding=kernel_size//2, groups=in_channels, bias=bias)
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=bias)
    
    def forward(self, x):
        return self.pointwise(self.depthwise(x))

class Attention(nn.Module):
    def __init__(self, dim, num_heads, bias):
        super(Attention, self).__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.qkv = nn.Conv2d(dim, dim*3, kernel_size=1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(dim*3, dim*3, kernel_size=3, stride=1, padding=1, groups=dim*3, bias=bias)
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        b,c,h,w = x.shape
        qkv = self.qkv_dwconv(self.qkv(x))
        q,k,v = qkv.chunk(3, dim=1)   
        q = rearrange(q, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        k = rearrange(k, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        v = rearrange(v, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        q = torch.nn.functional.normalize(q, dim=-1)
        k = torch.nn.functional.normalize(k, dim=-1)
        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = attn.softmax(dim=-1)
        out = (attn @ v)
        out = rearrange(out, 'b head c (h w) -> b (head c) h w', head=self.num_heads, h=h, w=w)
        return self.project_out(out)

class FeedForward(nn.Module):
    def __init__(self, dim, ffn_expansion_factor, bias):
        super(FeedForward, self).__init__()
        hidden_features = int(dim*ffn_expansion_factor)
        self.project_in = nn.Conv2d(dim, hidden_features*2, kernel_size=1, bias=bias)
        self.dwconv = nn.Conv2d(hidden_features*2, hidden_features*2, kernel_size=3, stride=1, padding=1, groups=hidden_features*2, bias=bias)
        self.project_out = nn.Conv2d(hidden_features, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        x = self.project_in(x)
        x1, x2 = self.dwconv(x).chunk(2, dim=1)
        x = F.gelu(x1) * x2
        return self.project_out(x)

##########################################################################
## UPDATED TransformerBlock: Masking AFTER MDTA
##########################################################################
class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, ffn_expansion_factor, bias, LayerNorm_type):
        super(TransformerBlock, self).__init__()
        self.norm1 = LayerNorm(dim, LayerNorm_type)
        self.attn = Attention(dim, num_heads, bias)
        self.norm2 = LayerNorm(dim, LayerNorm_type)
        self.ffn = FeedForward(dim, ffn_expansion_factor, bias)

    def forward(self, x, msb_mask=None):
        # 1. Attention path
        attn_out = self.attn(self.norm1(x))
        
        # Apply MSB mask immediately after MDTA
        if msb_mask is not None:
            attn_out = attn_out * msb_mask
            
        x = x + attn_out
        
        # 2. FFN path
        x = x + self.ffn(self.norm2(x))
        return x

##########################################################################
## Temporal Components with Masking AFTER Attention
##########################################################################
class MultiScaleAttention(nn.Module):
    def __init__(self, dim, num_heads, bias):
        super(MultiScaleAttention, self).__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.qkv_3x3 = nn.Conv2d(dim, dim*3, kernel_size=1, bias=bias)
        self.qkv_dwconv_3x3 = nn.Conv2d(dim*3, dim*3, kernel_size=3, stride=1, padding=1, groups=dim*3, bias=bias)
        self.qkv_5x5 = nn.Conv2d(dim, dim*3, kernel_size=1, bias=bias)
        self.qkv_dwconv_5x5 = nn.Conv2d(dim*3, dim*3, kernel_size=5, stride=1, padding=2, groups=dim*3, bias=bias)
        self.qkv_7x7 = nn.Conv2d(dim, dim*3, kernel_size=1, bias=bias)
        self.qkv_dwconv_7x7 = nn.Conv2d(dim*3, dim*3, kernel_size=7, stride=1, padding=3, groups=dim*3, bias=bias)
        self.project_out = nn.Conv2d(dim*3, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        b, c, h, w = x.shape
        qkv_3s = self.qkv_dwconv_3x3(self.qkv_3x3(x))
        qkv_5s = self.qkv_dwconv_5x5(self.qkv_5x5(x))
        qkv_7s = self.qkv_dwconv_7x7(self.qkv_7x7(x))
        q = torch.cat([qkv_3s.chunk(3,1)[0], qkv_5s.chunk(3,1)[0], qkv_7s.chunk(3,1)[0]], dim=1)
        k = torch.cat([qkv_3s.chunk(3,1)[1], qkv_5s.chunk(3,1)[1], qkv_7s.chunk(3,1)[1]], dim=1)
        v = torch.cat([qkv_3s.chunk(3,1)[2], qkv_5s.chunk(3,1)[2], qkv_7s.chunk(3,1)[2]], dim=1)
        q = rearrange(q, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        k = rearrange(k, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        v = rearrange(v, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        q, k = map(lambda t: F.normalize(t, dim=-1), (q, k))
        attn = (q @ k.transpose(-2, -1)) * self.temperature
        out = (attn.softmax(dim=-1) @ v)
        out = rearrange(out, 'b head c (h w) -> b (head c) h w', head=self.num_heads, h=h, w=w)
        return self.project_out(out)

class MultiScaleFeedForward(nn.Module):
    def __init__(self, dim, ffn_expansion_factor, bias):
        super(MultiScaleFeedForward, self).__init__()
        hidden = int(dim * ffn_expansion_factor)
        self.project_in = nn.Conv2d(dim, hidden*2, kernel_size=1, bias=bias)
        self.dw3 = nn.Conv2d(hidden*2, hidden*2, 3, 1, 1, groups=hidden*2, bias=bias)
        self.dw5 = nn.Conv2d(hidden*2, hidden*2, 5, 1, 2, groups=hidden*2, bias=bias)
        self.dw7 = nn.Conv2d(hidden*2, hidden*2, 7, 1, 3, groups=hidden*2, bias=bias)
        self.project_out = nn.Conv2d(hidden*3, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        x = self.project_in(x)
        o3 = F.gelu(self.dw3(x).chunk(2,1)[0]) * self.dw3(x).chunk(2,1)[1]
        o5 = F.gelu(self.dw5(x).chunk(2,1)[0]) * self.dw5(x).chunk(2,1)[1]
        o7 = F.gelu(self.dw7(x).chunk(2,1)[0]) * self.dw7(x).chunk(2,1)[1]
        return self.project_out(torch.cat([o3, o5, o7], dim=1))

class TemporalTransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, ffn_expansion_factor, bias, LayerNorm_type):
        super(TemporalTransformerBlock, self).__init__()
        self.norm1 = LayerNorm(dim, LayerNorm_type)
        self.attn = MultiScaleAttention(dim, num_heads, bias)
        self.norm2 = LayerNorm(dim, LayerNorm_type)
        self.ffn = MultiScaleFeedForward(dim, ffn_expansion_factor, bias)

    def forward(self, x, msb_mask=None):
        # 1. Attention path
        attn_out = self.attn(self.norm1(x))
        
        # Apply MSB mask immediately after Temporal Attention
        if msb_mask is not None:
            attn_out = attn_out * msb_mask
            
        x = x + attn_out
        
        # 2. FFN path
        x = x + self.ffn(self.norm2(x))
        return x

class TemporalAttention(nn.Module):
    def __init__(self, dim, num_frames, bias, LayerNorm_type, ffn_expansion_factor=2.66, num_blocks=4):
        super(TemporalAttention, self).__init__()
        self.num_frames = num_frames
        self.temporal_blocks = nn.ModuleList([
            TemporalTransformerBlock(dim=num_frames, num_heads=1, ffn_expansion_factor=ffn_expansion_factor, 
                                     bias=bias, LayerNorm_type=LayerNorm_type) for _ in range(num_blocks)
        ])

    def forward(self, x, msb_mask=None):
        B_T, C, H, W = x.shape
        T = self.num_frames
        B = B_T // T
        # (B*T, C, H, W) -> (C, B*T, H, W)
        x_in = rearrange(x, '(b t) c h w -> c (b t) h w', b=B, t=T)
        msb_t = rearrange(msb_mask, '(b t) c h w -> c (b t) h w', b=B, t=T) if msb_mask is not None else None
        
        for block in self.temporal_blocks:
            x_in = block(x_in, msb_t)
            
        return rearrange(x_in, 'c (b t) h w -> (b t) c h w', b=B, t=T)

##########################################################################
## Restormer Architecture with MSB Cascade
##########################################################################
class OverlapPatchEmbed(nn.Module):
    def __init__(self, in_c=3, embed_dim=48, bias=False):
        super(OverlapPatchEmbed, self).__init__()
        self.proj = nn.Conv2d(in_c, embed_dim, kernel_size=3, stride=1, padding=1, bias=bias)
    def forward(self, x): return self.proj(x)

class Downsample(nn.Module):
    def __init__(self, n_feat):
        super(Downsample, self).__init__()
        self.body = nn.Sequential(nn.Conv2d(n_feat, n_feat//2, 3, 1, 1, bias=False), nn.PixelUnshuffle(2))
    def forward(self, x): return self.body(x)

class Upsample(nn.Module):
    def __init__(self, n_feat):
        super(Upsample, self).__init__()
        self.body = nn.Sequential(nn.Conv2d(n_feat, n_feat*2, 3, 1, 1, bias=False), nn.PixelShuffle(2))
    def forward(self, x): return self.body(x)

class Restormer(nn.Module):
    def __init__(self, inp_channels=3, out_channels=3, dim=48, num_blocks=[4,6,6,8], 
                 num_refinement_blocks=4, heads=[1,2,4,8], ffn_expansion_factor=2.66, 
                 bias=False, LayerNorm_type='WithBias', num_frames=10, se_reduction=4,dual_pixel_task = False):
        super(Restormer, self).__init__()
        self.num_frames = num_frames
        self.patch_embed = OverlapPatchEmbed(inp_channels, dim)

        self.se_levels = nn.ModuleList([SEBlock(int(dim*2**i), se_reduction) for i in range(4)])
        self.down_cascades = nn.ModuleList([Downsample(int(dim*2**i)) for i in range(3)])
        self.img_convs = nn.ModuleList([
            DepthwiseSeparableConv(12, int(dim*2**1)),
            DepthwiseSeparableConv(48, int(dim*2**2)),
            DepthwiseSeparableConv(192, int(dim*2**3))
        ])

        # Encoder Levels
        self.encoder_level1 = nn.ModuleList([TransformerBlock(dim, heads[0], ffn_expansion_factor, bias, LayerNorm_type) for _ in range(num_blocks[0])])
        self.encoder_level2 = nn.ModuleList([TransformerBlock(int(dim*2), heads[1], ffn_expansion_factor, bias, LayerNorm_type) for _ in range(num_blocks[1])])
        self.encoder_level3 = nn.ModuleList([TransformerBlock(int(dim*4), heads[2], ffn_expansion_factor, bias, LayerNorm_type) for _ in range(num_blocks[2])])
        self.latent = nn.ModuleList([TransformerBlock(int(dim*8), heads[3], ffn_expansion_factor, bias, LayerNorm_type) for _ in range(num_blocks[3])])

        # Temporal Skip Connections
        self.temporal_skips = nn.ModuleList([
            TemporalAttention(num_frames, num_frames, bias, LayerNorm_type, ffn_expansion_factor) for _ in range(3)
        ])

        # Decoder
        self.up4_3 = Upsample(int(dim*8))
        self.reduce3 = nn.Conv2d(int(dim*8), int(dim*4), 1)
        self.decoder_level3 = nn.ModuleList([TransformerBlock(int(dim*4), heads[2], ffn_expansion_factor, bias, LayerNorm_type) for _ in range(num_blocks[2])])

        self.up3_2 = Upsample(int(dim*4))
        self.reduce2 = nn.Conv2d(int(dim*4), int(dim*2), 1)
        self.decoder_level2 = nn.ModuleList([TransformerBlock(int(dim*2), heads[1], ffn_expansion_factor, bias, LayerNorm_type) for _ in range(num_blocks[1])])

        self.up2_1 = Upsample(int(dim*2))
        self.decoder_level1 = nn.ModuleList([TransformerBlock(int(dim*2), heads[0], ffn_expansion_factor, bias, LayerNorm_type) for _ in range(num_blocks[0])])
        self.refinement = nn.ModuleList([TransformerBlock(int(dim*2), heads[0], ffn_expansion_factor, bias, LayerNorm_type) for _ in range(num_refinement_blocks)])

        self.output = nn.Conv2d(int(dim*2), out_channels, 3, 1, 1)

    def forward(self, inp_img):
        # 1. Multi-Resolution MSB Extraction (Bits 7|6|5)
        m1 = extract_msb_mask(inp_img)
        m2 = extract_msb_mask(F.pixel_unshuffle(inp_img, 2).view(inp_img.shape[0],3,4,inp_img.shape[2]//2,inp_img.shape[3]//2).mean(2))
        m3 = extract_msb_mask(F.pixel_unshuffle(inp_img, 4).view(inp_img.shape[0],3,16,inp_img.shape[2]//4,inp_img.shape[3]//4).mean(2))
        m4 = extract_msb_mask(F.pixel_unshuffle(inp_img, 8).view(inp_img.shape[0],3,64,inp_img.shape[2]//8,inp_img.shape[3]//8).mean(2))

        # 2. Encoder Path
        enc1 = self.patch_embed(inp_img)
        enc1 = self.se_levels[0](enc1)
        for b in self.encoder_level1: enc1 = b(enc1, m1)

        enc2 = self.se_levels[1]((self.down_cascades[0](enc1) * self.img_convs[0](F.pixel_unshuffle(inp_img, 2))) + self.down_cascades[0](enc1))
        for b in self.encoder_level2: enc2 = b(enc2, m2)

        enc3 = self.se_levels[2]((self.down_cascades[1](enc2) * self.img_convs[1](F.pixel_unshuffle(inp_img, 4))) + self.down_cascades[1](enc2))
        for b in self.encoder_level3: enc3 = b(enc3, m3)

        lat = self.se_levels[3]((self.down_cascades[2](enc3) * self.img_convs[2](F.pixel_unshuffle(inp_img, 8))) + self.down_cascades[2](enc3))
        for b in self.latent: lat = b(lat, m4)

        # 3. Decoder with Temporal Skips
        # Temporal Attention applied with MSB masks
        s3 = self.temporal_skips[0](enc3, m3)
        s2 = self.temporal_skips[1](enc2, m2)
        s1 = self.temporal_skips[2](enc1, m1)

        dec3 = self.reduce3(torch.cat([self.up4_3(lat), s3], 1))
        for b in self.decoder_level3: dec3 = b(dec3, m3)

        dec2 = self.reduce2(torch.cat([self.up3_2(dec3), s2], 1))
        for b in self.decoder_level2: dec2 = b(dec2, m2)

        dec1 = torch.cat([self.up2_1(dec2), s1], 1)
        for b in self.decoder_level1: dec1 = b(dec1, m1)
        for b in self.refinement: dec1 = b(dec1, m1)

        return self.output(dec1) + inp_img