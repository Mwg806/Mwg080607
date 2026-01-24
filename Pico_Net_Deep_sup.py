import torch
import torch.nn as nn
import torch.nn.functional as F

# 尝试导入 thop 用于计算 FLOPs
try:
    from thop import profile
    from thop import clever_format
    THOP_AVAILABLE = True
except ImportError:
    THOP_AVAILABLE = False
    print("提示: 未检测到 'thop' 库。如需计算 FLOPs，请运行 'pip install thop'")

# ==========================================
# 0. 基础工具组件
# ==========================================

def fuse_bn(conv, bn):
    """核心工具：将 Conv2d 和 BatchNorm2d 融合为一个 Conv2d"""
    w = conv.weight
    mean = bn.running_mean
    var_sqrt = torch.sqrt(bn.running_var + bn.eps)
    
    beta = bn.weight
    gamma = bn.bias

    if conv.bias is not None:
        b = conv.bias
    else:
        b = mean.new_zeros(mean.shape)

    w = w * (beta / var_sqrt).reshape([conv.out_channels, 1, 1, 1])
    b = (b - mean) * (beta / var_sqrt) + gamma
    
    fused_conv = nn.Conv2d(
        conv.in_channels,
        conv.out_channels,
        conv.kernel_size,
        conv.stride,
        conv.padding,
        groups=conv.groups,
        bias=True
    )
    fused_conv.weight.data = w
    fused_conv.bias.data = b
    return fused_conv

# 1. SE 模块
try:
    from timm.layers import SqueezeExcite
except ImportError:
    try:
        from timm.models.layers import SqueezeExcite
    except ImportError:
        class SqueezeExcite(nn.Module):
            def __init__(self, in_chs, rd_ratio=0.25):
                super().__init__()
                reduced_chs = max(1, int(in_chs * rd_ratio))
                self.conv_reduce = nn.Conv2d(in_chs, reduced_chs, 1)
                self.act1 = nn.ReLU(inplace=True)
                self.conv_expand = nn.Conv2d(reduced_chs, in_chs, 1)
                self.gate = nn.Sigmoid()

            def forward(self, x):
                x_se = x.mean((2, 3), keepdim=True)
                x_se = self.conv_reduce(x_se)
                x_se = self.act1(x_se)
                x_se = self.conv_expand(x_se)
                return x * self.gate(x_se)

# 2. 非对称深度可分离卷积
class AsymmetricDW(nn.Module):
    def __init__(self, ed):
        super().__init__()
        self.conv_v = nn.Conv2d(ed, ed, (3, 1), 1, (1, 0), groups=ed, bias=False)
        self.conv_h = nn.Conv2d(ed, ed, (1, 3), 1, (0, 1), groups=ed, bias=False)
        self.bn = nn.BatchNorm2d(ed)
        self.deploy = False

    def forward(self, x):
        if self.deploy:
            return self.conv_h(self.conv_v(x))
        return self.bn(self.conv_h(self.conv_v(x)))

    def switch_to_deploy(self):
        if not self.deploy:
            self.conv_h = fuse_bn(self.conv_h, self.bn)
            del self.bn
            self.deploy = True

# 3. 通道重排
class ChannelShuffle(nn.Module):
    def __init__(self, groups):
        super().__init__()
        self.groups = groups

    def forward(self, x):
        b, c, h, w = x.shape
        x = x.view(b, self.groups, c // self.groups, h, w)
        x = x.transpose(1, 2).contiguous()
        x = x.view(b, c, h, w)
        return x

# ==========================================
# 1. 极致轻量化 Block (UltraLightRepBlock)
# ==========================================

class UltraLightRepBlock(nn.Module):
    def __init__(self, inp, oup, kernel_size, stride, use_se, use_hs, expansion=1.0, group_pw=True):
        super().__init__()
        self.identity = stride == 1 and inp == oup
        hidden_dim = int(inp * expansion)
        g = 2 if (group_pw and inp % 2 == 0 and hidden_dim % 2 == 0 and oup % 2 == 0) else 1

        if stride == 2:
            self.token_mixer = nn.Sequential(
                nn.Conv2d(inp, inp, kernel_size, stride, (kernel_size - 1) // 2, groups=inp, bias=False),
                nn.BatchNorm2d(inp),
            )
        else:
            if kernel_size == 3:
                self.token_mixer = AsymmetricDW(inp)
            else:
                self.token_mixer = nn.Sequential(
                    nn.Conv2d(inp, inp, kernel_size, 1, (kernel_size - 1) // 2, groups=inp, bias=False),
                    nn.BatchNorm2d(inp),
                )

        self.se = SqueezeExcite(inp, rd_ratio=0.25) if use_se else nn.Identity()

        self.channel_mixer = nn.Sequential(
            nn.Conv2d(inp, hidden_dim, 1, 1, 0, groups=g, bias=False),
            nn.BatchNorm2d(hidden_dim),
            ChannelShuffle(g) if g > 1 else nn.Identity(),
            nn.Hardswish() if use_hs else nn.ReLU(),
            nn.Conv2d(hidden_dim, oup, 1, 1, 0, groups=g, bias=False),
            nn.BatchNorm2d(oup),
            ChannelShuffle(g) if g > 1 else nn.Identity()
        )

    def forward(self, x):
        y = self.token_mixer(x)
        y = self.se(y)
        y = self.channel_mixer(y)
        if self.identity:
            return x + y
        return y

    def switch_to_deploy(self):
        if isinstance(self.token_mixer, AsymmetricDW):
            self.token_mixer.switch_to_deploy()
        elif isinstance(self.token_mixer, nn.Sequential):
            fused = fuse_bn(self.token_mixer[0], self.token_mixer[1])
            self.token_mixer = fused
        
        fused_pw1 = fuse_bn(self.channel_mixer[0], self.channel_mixer[1])
        fused_pw2 = fuse_bn(self.channel_mixer[4], self.channel_mixer[5])
        
        new_mixer = nn.Sequential(
            fused_pw1, nn.Identity(), self.channel_mixer[2], self.channel_mixer[3],
            fused_pw2, nn.Identity(), self.channel_mixer[6]
        )
        self.channel_mixer = new_mixer

# ==========================================
# 2. 网络架构 (RepLBUNet_UltraLight)
# ==========================================

class RepLBUNet_UltraLight(nn.Module):
    def __init__(self, in_channels=3, num_classes=1, channels=[8, 16, 24, 32], gt_ds=True):
        super().__init__()
        c = channels
        exp_enc = 1.0
        exp_dec = 1.0
        self.gt_ds = gt_ds 
        
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, c[0], 3, 2, 1, bias=False),
            nn.BatchNorm2d(c[0]),
            nn.Hardswish()
        )

        self.enc1 = UltraLightRepBlock(c[0], c[1], 3, 1, False, False, exp_enc)
        self.enc2_down = UltraLightRepBlock(c[1], c[2], 3, 2, True, True, exp_enc)
        self.enc2_block = UltraLightRepBlock(c[2], c[2], 3, 1, True, True, exp_enc)
        self.enc3_down = UltraLightRepBlock(c[2], c[3], 3, 2, True, True, exp_enc)
        self.enc3_block = UltraLightRepBlock(c[3], c[3], 3, 1, True, True, exp_enc)
        self.bottleneck_down = UltraLightRepBlock(c[3], c[3], 7, 2, True, True, exp_enc)
        self.bottleneck_block = UltraLightRepBlock(c[3], c[3], 7, 1, True, True, exp_enc)
        self.up_sample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        
        self.dec3_fuse = nn.Sequential(nn.Conv2d(c[3] * 2, c[2], 1, bias=False), nn.BatchNorm2d(c[2]), nn.ReLU())
        self.dec3_block = UltraLightRepBlock(c[2], c[2], 3, 1, True, False, exp_dec)
        self.dec2_fuse = nn.Sequential(nn.Conv2d(c[2] * 2, c[1], 1, bias=False), nn.BatchNorm2d(c[1]), nn.ReLU())
        self.dec2_block = UltraLightRepBlock(c[1], c[1], 3, 1, True, False, exp_dec)
        self.dec1_fuse = nn.Sequential(nn.Conv2d(c[1] * 2, c[0], 1, bias=False), nn.BatchNorm2d(c[0]), nn.ReLU())
        self.dec1_block = UltraLightRepBlock(c[0], c[0], 3, 1, False, False, exp_dec)
        
        self.final_up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.head = nn.Conv2d(c[0], num_classes, 1)

        if self.gt_ds:
            self.ds_head3 = nn.Conv2d(c[2], num_classes, 1)
            self.ds_head2 = nn.Conv2d(c[1], num_classes, 1)
            self.ds_head1 = nn.Conv2d(c[0], num_classes, 1)

    def forward(self, x):
        H, W = x.shape[2], x.shape[3]
        x1 = self.stem(x)
        x1 = self.enc1(x1)
        x2 = self.enc2_block(self.enc2_down(x1))
        x3 = self.enc3_block(self.enc3_down(x2))
        x_bn = self.bottleneck_block(self.bottleneck_down(x3))

        d3 = self.up_sample(x_bn)
        d3 = torch.cat([d3, x3], dim=1)
        d3 = self.dec3_block(self.dec3_fuse(d3))

        d2 = self.up_sample(d3)
        d2 = torch.cat([d2, x2], dim=1)
        d2 = self.dec2_block(self.dec2_fuse(d2))

        d1 = self.up_sample(d2)
        d1 = torch.cat([d1, x1], dim=1)
        d1 = self.dec1_block(self.dec1_fuse(d1))

        out_final = self.head(self.final_up(d1))

        if self.gt_ds:
            p3 = self.ds_head3(d3)
            p2 = self.ds_head2(d2)
            p1 = self.ds_head1(d1)
            p3 = F.interpolate(p3, size=(H, W), mode='bilinear', align_corners=True)
            p2 = F.interpolate(p2, size=(H, W), mode='bilinear', align_corners=True)
            p1 = F.interpolate(p1, size=(H, W), mode='bilinear', align_corners=True)
            return (torch.sigmoid(p3), torch.sigmoid(p2), torch.sigmoid(p1)), torch.sigmoid(out_final)
        else:
            return torch.sigmoid(out_final)

    def switch_to_deploy(self):
        self.stem[0] = fuse_bn(self.stem[0], self.stem[1])
        self.stem[1] = nn.Identity()
        for m in self.modules():
            if isinstance(m, UltraLightRepBlock):
                m.switch_to_deploy()
        for fuse_layer in [self.dec3_fuse, self.dec2_fuse, self.dec1_fuse]:
            fuse_layer[0] = fuse_bn(fuse_layer[0], fuse_layer[1])
            fuse_layer[1] = nn.Identity()
        # 注意: 如果推理时不需要 deep supervision，可以删除 self.ds_head 部分来进一步减少显存，但通常不计算在推理FLOPs中

# ==========================================
# 3. 参数量与 FLOPs 统计
# ==========================================

def count_parameters(model):
    """统计需要梯度的参数量"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

if __name__ == "__main__":
    # 1. 实例化训练模式 (Deep Supervision 开启)
    model = RepLBUNet_UltraLight(gt_ds=True)
    model.train()
    
    input_tensor = torch.randn(1, 3, 256, 256)

    print("="*50)
    print(" >>> 模式 1: 训练模式 (Training Mode) <<<")
    print("="*50)
    
    # 统计参数量
    train_params = count_parameters(model)
    print(f"可学习参数量 (Trainable Params): {train_params / 1e6:.4f} M (百万)")

    # 统计 FLOPs (如果安装了 thop)
    if THOP_AVAILABLE:
        # 注意: thop 默认会把所有层都跑一遍，包括 Deep Supervision Heads
        flops_train, params_thop = profile(model, inputs=(input_tensor, ), verbose=False)
        flops_train_fmt, params_train_fmt = clever_format([flops_train, params_thop], "%.3f")
        print(f"训练时计算量 (FLOPs): {flops_train_fmt}")
        print(f"训练时参数量 (Params): {params_train_fmt}")
    else:
        print("未安装 thop，跳过 FLOPs 计算。")

    print("\n" + "="*50)
    print(" >>> 模式 2: 部署/推理模式 (Deploy Mode) <<<")
    print("="*50)
    
    # 2. 切换到部署模式 (融合 BN)
    model.switch_to_deploy()
    model.eval()
    
    # 这里的 gt_ds 仍然是 True，但通常在推理时我们会忽略中间输出。
    # 为了准确计算推理时的开销，我们可以手动将 gt_ds 关闭，或者只看 final output 的计算路径。
    # 这里我们修改一下属性来模拟真实的纯推理场景：
    model.gt_ds = False # 关闭深层监督分支计算

    deploy_params = count_parameters(model)
    print(f"推理参数量 (Inference Params): {deploy_params / 1e6:.4f} M (百万)")
    
    if THOP_AVAILABLE:
        flops_deploy, params_thop_deploy = profile(model, inputs=(input_tensor, ), verbose=False)
        flops_deploy_fmt, params_deploy_fmt = clever_format([flops_deploy, params_thop_deploy], "%.3f")
        print(f"推理计算量 (Inference FLOPs): {flops_deploy_fmt}")
        print(f"推理参数量 (Params): {params_deploy_fmt}")
        
        # 对比
        print("-" * 30)
        print(f"FLOPs 降低: {flops_train/1e9 - flops_deploy/1e9:.4f} G")
        print(f"Params 减少: {(train_params - deploy_params)/1e6:.4f} M")
    
    # 最终输出测试
    with torch.no_grad():
        out = model(input_tensor)
        print(f"\n最终输出尺寸: {out.shape}")