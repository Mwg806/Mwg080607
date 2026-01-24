import torch
import torchvision.transforms.functional as TF
import random
import numpy as np
import os
import logging
import logging.handlers
import torch.nn.functional as F
from typing import Union, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
# ... 其他原本的 import
def set_seed(seed):
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True # 开启这个可以加速固定尺寸的训练
    torch.backends.cudnn.deterministic = False # 追求速度时通常设为False

def get_logger(name, log_dir):
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    info_name = os.path.join(log_dir, '{}.info.log'.format(name))
    info_handler = logging.handlers.TimedRotatingFileHandler(info_name, when='D', encoding='utf-8')
    info_handler.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
    info_handler.setFormatter(formatter)
    logger.addHandler(info_handler)
    return logger

def log_config_info(config, logger):
    config_dict = config.__dict__
    logger.info('#----------Config info----------#')
    for k, v in config_dict.items():
        if not k.startswith('_'):
            logger.info(f'{k}: {v}')

def get_optimizer(config, model):
    # 保持原有的 optimizer 逻辑，这里省略冗长的 if-else，只保留核心结构
    # 您可以直接复制原来的 get_optimizer 代码
    if config.opt == 'AdamW':
        return torch.optim.AdamW(model.parameters(), lr=config.lr, betas=config.betas, eps=config.eps, weight_decay=config.weight_decay)
    elif config.opt == 'SGD':
        return torch.optim.SGD(model.parameters(), lr=config.lr, momentum=config.momentum, weight_decay=config.weight_decay)
    # ... (其他优化器逻辑保持不变)
    return torch.optim.AdamW(model.parameters(), lr=config.lr) # 默认

def get_scheduler(config, optimizer):
    # 保持原有 scheduler 逻辑
    if config.sch == 'CosineAnnealingLR':
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.T_max, eta_min=config.eta_min)
    return torch.optim.lr_scheduler.StepLR(optimizer, step_size=100, gamma=0.1) # 默认兜底

# -------- Transforms (针对 PIL 和 Tensor 优化) --------

class myResize:
    def __init__(self, size_h=256, size_w=256):
        self.size = (size_h, size_w)
    def __call__(self, data):
        # TF.resize 支持 PIL Image，且使用双线性插值(默认)
        # 对于 Mask (L模式)，建议使用 nearest 防止产生杂色，但这里为了简单统一用默认即可，或者显式指定
        if len(data) == 3:
            img, msk, pnt = data
            return TF.resize(img, self.size), TF.resize(msk, self.size, interpolation=TF.InterpolationMode.NEAREST), TF.resize(pnt, self.size, interpolation=TF.InterpolationMode.NEAREST)
        else: 
            img, msk = data
            return TF.resize(img, self.size), TF.resize(msk, self.size, interpolation=TF.InterpolationMode.NEAREST)

class myRandomHorizontalFlip:
    def __init__(self, p=0.5):
        self.p = p
    def __call__(self, data):
        if random.random() < self.p:
            if len(data) == 3:
                return TF.hflip(data[0]), TF.hflip(data[1]), TF.hflip(data[2])
            else:
                return TF.hflip(data[0]), TF.hflip(data[1])
        return data

class myRandomVerticalFlip:
    def __init__(self, p=0.5):
        self.p = p
    def __call__(self, data):
        if random.random() < self.p:
            if len(data) == 3:
                return TF.vflip(data[0]), TF.vflip(data[1]), TF.vflip(data[2])
            else:
                return TF.vflip(data[0]), TF.vflip(data[1])
        return data

class myRandomRotation:
    def __init__(self, p=0.5, degree=[0, 360]):
        self.p = p
        self.degree = degree
    def __call__(self, data):
        if random.random() < self.p:
            angle = random.uniform(self.degree[0], self.degree[1])
            if len(data) == 3:
                return TF.rotate(data[0], angle), TF.rotate(data[1], angle), TF.rotate(data[2], angle)
            else:
                return TF.rotate(data[0], angle), TF.rotate(data[1], angle)
        return data

class myToTensor:
    """将 PIL Image 转为 Tensor。
    PIL (H, W, C) [0, 255] -> Tensor (C, H, W) [0.0, 1.0]
    """
    def __call__(self, data):
        if len(data) == 3:
            return TF.to_tensor(data[0]), TF.to_tensor(data[1]), TF.to_tensor(data[2])
        else:
            return TF.to_tensor(data[0]), TF.to_tensor(data[1])

class myNormalize:
    """对 Tensor 进行归一化。输入范围 [0, 1]"""
    def __init__(self, data_name, train=True):
        # 将原始 0-255 的 mean/std 转换为 0-1 范围
        if data_name == 'isic18':
            if train:
                self.mean = [157.561/255.0] * 3
                self.std = [26.706/255.0] * 3
            else:
                self.mean = [149.034/255.0] * 3
                self.std = [32.022/255.0] * 3
        # ... 其他数据集同理，这里省略
        else:
            self.mean = [0.5, 0.5, 0.5]
            self.std = [0.5, 0.5, 0.5]

    def __call__(self, data):
        # TF.normalize 只处理 tensor
        img = data[0]
        img = TF.normalize(img, self.mean, self.std)
        # 不再做那个奇怪的 min-max * 255 操作，保持标准的 normalize 结果
        
        # 重新打包返回
        if len(data) == 3:
            return img, data[1], data[2]
        else:
            return img, data[1]
# utils.py 中补全以下 Loss 类定义
import torch.nn as nn

class BCELoss(nn.Module):
    def __init__(self):
        super(BCELoss, self).__init__()
        self.bceloss = nn.BCELoss()

    def forward(self, pred, target):
        size = pred.size(0)
        pred_ = pred.view(size, -1)
        target_ = target.view(size, -1)
        return self.bceloss(pred_, target_)

class DiceLoss(nn.Module):
    def __init__(self):
        super(DiceLoss, self).__init__()

    def forward(self, pred, target):
        smooth = 1
        size = pred.size(0)
        pred_ = pred.view(size, -1)
        target_ = target.view(size, -1)
        intersection = pred_ * target_
        dice_score = (2 * intersection.sum(1) + smooth)/(pred_.sum(1) + target_.sum(1) + smooth)
        dice_loss = 1 - dice_score.sum()/size
        return dice_loss

class BceDiceLoss(nn.Module):
    def __init__(self, wb=1, wd=1):
        super(BceDiceLoss, self).__init__()
        self.bce = BCELoss()
        self.dice = DiceLoss()
        self.wb = wb
        self.wd = wd

    def forward(self, pred, target):
        bceloss = self.bce(pred, target)
        diceloss = self.dice(pred, target)
        loss = self.wd * diceloss + self.wb * bceloss
        return loss
    

class GT_BceDiceLoss(nn.Module):
    def __init__(self, wb=1, wd=1):
        super(GT_BceDiceLoss, self).__init__()
        self.bcedice = BceDiceLoss(wb, wd)

    def forward(self, preds, target):
        # 自动判断输入是否为元组（Deep Supervision）
        if isinstance(preds, tuple):
            gt_pre, out = preds  # 解包：gt_pre是((p3,p2,p1)), out是final
            
            # 计算最终层的 Loss
            loss_final = self.bcedice(out, target)
            
            # 计算中间层的 Loss
            p3, p2, p1 = gt_pre
            loss_p1 = self.bcedice(p1, target) * 0.5
            loss_p2 = self.bcedice(p2, target) * 0.3
            loss_p3 = self.bcedice(p3, target) * 0.1
            
            return loss_final + loss_p1 + loss_p2 + loss_p3
        else:
            # 如果没有深层监督，直接计算
            print("Not tuple")

            return self.bcedice(preds, target)
        
        
        
        
        
        
        


class FocalLoss(nn.Module):
    def __init__(self, alpha=0.75, gamma=2.0):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, pred, target):
        # [修改1] 强制转换为 float32 防止半精度(float16)溢出
        pred = pred.float()
        target = target.float()
        
        size = pred.size(0)
        pred_ = pred.view(size, -1)
        target_ = target.view(size, -1)
        
        # [修改2] 增大 eps，从 1e-8 改为 1e-6 (对数值稳定性提升巨大)
        eps = 1e-6
        pred_ = torch.clamp(pred_, eps, 1.0 - eps)
        
        pt = torch.where(target_ == 1, pred_, 1 - pred_)
        alpha_t = torch.where(target_ == 1, self.alpha, 1 - self.alpha)
        
        loss = - alpha_t * torch.pow((1.0 - pt), self.gamma) * torch.log(pt)
        
        return loss.mean()
    
    
    
    
    
    
    
class FocalDiceLoss(nn.Module):
    def __init__(self, wb=1, wd=1):
        super(FocalDiceLoss, self).__init__()
        # [修改] 这里不再使用普通的 BCELoss，而是使用 FocalLoss
        self.focal = FocalLoss(alpha=0.25, gamma=2.0) 
        self.dice = DiceLoss()
        self.wb = wb
        self.wd = wd

    def forward(self, pred, target):
        focalloss = self.focal(pred, target)
        diceloss = self.dice(pred, target)
        # 组合 Loss
        loss = self.wd * diceloss + self.wb * focalloss
        return loss
    


class GT_FocalDiceLoss(nn.Module):
    def __init__(self, wb=1, wd=1):
        super(GT_FocalDiceLoss, self).__init__()
        self.bcedice = FocalDiceLoss(wb, wd)

    # [修改] 入参改为 preds, target (只接两个参数，适配 engine.py)
    def forward(self, preds, target):
        # 1. 判断是否是 Deep Supervision 的元组输出
        if isinstance(preds, tuple):
            # 手动解包：preds = (中间层结果, 最终结果)
            gt_pre, out = preds 
            
            # --- 计算 Loss ---
            loss_final = self.bcedice(out, target)
            
            # 解包中间层
            p3, p2, p1 = gt_pre
            
            loss_p1 = self.bcedice(p1, target) * 0.5
            loss_p2 = self.bcedice(p2, target) * 0.3
            loss_p3 = self.bcedice(p3, target) * 0.1
            
            return loss_final + loss_p1 + loss_p2 + loss_p3
            
        else:
            # 如果有一天你关闭了 deep supervision，或者是在验证模式
            # preds 就是直接的一个 tensor
            return self.bcedice(preds, target)
        
        
        
class AdaptiveRegionSpecificDice(nn.Module):
    def __init__(self,
                 region_size: Union[int, Tuple[int, int]], # 修改了这里
                 A: float = 0.3,
                 B: float = 0.4,
                 epsilon: float = 1e-6,
                 weights: Tuple[float, float] = (1, 1)     # 修改了这里
                 ):
        super(AdaptiveRegionSpecificDice, self).__init__()
        self.region_size = region_size
        self.epsilon = epsilon
        self.weights = weights
        self.A = A
        self.B = B
        # 注意：这里需要确保 BceDiceLoss 已经在 utils.py 前面定义过了
        self.dice_ce = BceDiceLoss()

    def forward(self, pred, gt):
        """
        pred: (B, C, H, W)
        gt: (B, C, H, W)
        """

        if isinstance(self.region_size, int):
            region_size = (self.region_size, self.region_size)
        else:
            region_size = self.region_size

        dice_ce = self.dice_ce(pred, gt)
        
        # Unfold 操作
        # pred: (B , region_size*region_size*C, num_regions)
        pred_unfolded = F.unfold(pred, kernel_size=region_size, stride=region_size) 
        gt_unfolded = F.unfold(gt, kernel_size=region_size, stride=region_size)

        tp = torch.sum(pred_unfolded * gt_unfolded, dim=1) # (B, num_regions)
        fp = torch.sum(pred_unfolded * (1 - gt_unfolded), dim=1)
        fn = torch.sum((1 - pred_unfolded) * gt_unfolded, dim=1)

        dinominator = (fp + fn + self.epsilon)
        alpha = self.A + self.B * ((fp + self.epsilon) / dinominator)
        beta = self.A + self.B * ((fn + self.epsilon) / dinominator)

        adaptive_dice = (1 - (tp + self.epsilon) / (tp + alpha * fp + beta * fn + self.epsilon))
        adaptive_dice = adaptive_dice.mean()

        loss = self.weights[0] * adaptive_dice + self.weights[1] * dice_ce

        return loss
    
class GT_AdaptiveRegionSpecificDice(nn.Module):
    def __init__(self, 
                 region_size: Union[int, Tuple[int, int]], 
                 A: float = 0.3, 
                 B: float = 0.4, 
                 epsilon: float = 1e-6, 
                 weights: Tuple[float, float] = (1, 1)):
        super(GT_AdaptiveRegionSpecificDice, self).__init__()
        self.adaptive_dice = AdaptiveRegionSpecificDice(
            region_size=region_size, A=A, B=B, epsilon=epsilon, weights=weights
        )

    def forward(self, preds, target):
        if isinstance(preds, tuple):
            gt_pre, out = preds
            loss_final = self.adaptive_dice(out, target)
            
            p3, p2, p1 = gt_pre
            loss_p1 = self.adaptive_dice(p1, target) * 0.5
            loss_p2 = self.adaptive_dice(p2, target) * 0.3
            loss_p3 = self.adaptive_dice(p3, target) * 0.1
            
            return loss_final + loss_p1 + loss_p2 + loss_p3
        else:
            return self.adaptive_dice(preds, target)