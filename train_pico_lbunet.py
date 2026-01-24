import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from dataset import NPY_datasets
from tensorboardX import SummaryWriter

# [关键] 导入你定义的新网络
# 请确保 Pico_rep_unet.py 在同一目录下
from Pico_Net_Deep_sup import RepLBUNet_UltraLight

# 导入 engine
from engine import train_one_epoch, val_one_epoch
import os
import sys
from utils import *
from config_original import setting_config
import warnings

warnings.filterwarnings("ignore")


# ==============================================================================
# 1. 自定义 Loss 函数 (BCE + Dice)
# ==============================================================================
class StructureLoss(nn.Module):
    def __init__(self):
        super(StructureLoss, self).__init__()
        self.bce = nn.BCELoss()

    def forward(self, pred, mask):
        # pred 和 mask 的 shape 必须一致，例如 [B, 1, H, W]
        bce_loss = self.bce(pred, mask)

        smooth = 1e-5
        intersection = (pred * mask).sum()
        union = pred.sum() + mask.sum()
        dice_loss = 1 - (2. * intersection + smooth) / (union + smooth)

        return 0.5 * bce_loss + 0.5 * dice_loss


# ==============================================================================
# 2. 模型包装器 (Wrapper)
# 作用：确保输出经过 Sigmoid，适配 BCELoss
# ==============================================================================
# class RepLBUNetWrapper(torch.nn.Module):
#     def __init__(self, model):
#         super().__init__()
#         self.model = model

#     def forward(self, x):
#         res = self.model(x)
#         # 防止意外的 tuple 嵌套
#         if isinstance(res, tuple):
#             res = res[0]
#         # 加上 Sigmoid，归一化到 [0, 1]
#         return torch.sigmoid(res)
# class RepLBUNetWrapper(torch.nn.Module):
#     def __init__(self, model):
#         super().__init__()
#         self.model = model

#     def forward(self, x):
#         res = self.model(x)
        
#         # 1. 统一提取核心输出 (如果是元组则取第一个)
#         if isinstance(res, tuple):
#             res = res[0]
            
#         # 2. 核心：将 Logits 归一化到 [0, 1] 概率空间
#         # 这样 engine.py 里的 (out > config.threshold) 判定才准确
#         out = torch.sigmoid(res)
        
#         # 3. 动态对齐：
#         # 如果是训练模式 (model.train())，通常 engine 只需要一个 Loss，返回 out 即可
#         # 如果是评估模式 (model.eval())，必须返回 3 个值来适配 engine.py 的解包逻辑
#         if self.training:
#             return out # 对应 engine 中的 gt_pre, key_points, out
            
#         else:
#             return None,None,out

# ==============================================================================
# 2. 模型包装器 (Wrapper) - 修复版
# ==============================================================================
class RepLBUNetWrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        # 模型输出结构: ((p3, p2, p1), final_out)
        # 注意：模型内部已经做了 torch.sigmoid，这里拿到的已经是概率图
        res = self.model(x)
        
        # --- 训练模式 ---
        if self.training:
            # 直接返回完整元组，交给支持深层监督的 Loss 函数处理
            # 这里的 res 是 ((p3, p2, p1), final_out)
            return res 
            
        # --- 验证/推理模式 ---
        else:
            # 我们只需要最终的输出用于计算指标
            if isinstance(res, tuple):
                # res[0] 是中间层元组 ((p3, p2, p1))
                # res[1] 是最终输出 final_out <--- 我们要这个
                final_out = res[1]
            else:
                final_out = res

            # 适配 engine.py 的解包逻辑 (return None, None, out)
            return None, None, final_out
def main(config):
    # 1. 初始化日志和目录
    print('#----------Creating logger----------#')
    sys.path.append(config.work_dir + '/')
    log_dir = os.path.join(config.work_dir, 'log')
    checkpoint_dir = os.path.join(config.work_dir, 'checkpoints')
    outputs = os.path.join(config.work_dir, 'outputs')

    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(outputs, exist_ok=True)

    global logger
    logger = get_logger('train', log_dir)
    
    # [修改点1] 显式初始化 writer，不使用 global，避免自动传参工具找不到
    writer = SummaryWriter(config.work_dir + 'summary')

    log_config_info(config, logger)

    # 2. 初始化 GPU
    print('#----------GPU init----------#')
    os.environ["CUDA_VISIBLE_DEVICES"] = config.gpu_id
    set_seed(42)
    torch.cuda.empty_cache()

    # 3. 准备数据
    print('#----------Preparing dataset----------#')
    train_dataset = NPY_datasets(config.data_path, config, train=True)
    train_loader = DataLoader(train_dataset,
                              batch_size=config.batch_size,
                              shuffle=True,
                              pin_memory=True,
                              num_workers=16,
                              drop_last=True) # drop_last 防止 BN 报错

    val_dataset = NPY_datasets(config.data_path, config, train=False)
    val_loader = DataLoader(val_dataset,
                            batch_size=1,
                            shuffle=False,
                            pin_memory=True,
                            num_workers=16,
                            drop_last=False)

    # 4. 准备模型 (使用新的 Ultra-Light 架构)
    print('#----------Preparing Model (Ultra-Light)----------#')
    model_cfg = config.model_config
    c_list = model_cfg.get('c_list', [8, 16, 24, 32])

    # [修改点2] 实例化 RepLBUNet_UltraLight
    model = RepLBUNet_UltraLight(
        in_channels=model_cfg['input_channels'],
        num_classes=model_cfg['num_classes'],
        channels=c_list
    )

    train_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Training Model Params: {train_params / 1e6:.6f}M")

    model = model.cuda()
    criterion = config.criterion
    optimizer = get_optimizer(config, model)
    scheduler = get_scheduler(config, optimizer)

    # 使用 Wrapper 包装模型 (用于训练时输出 Sigmoid 结果)
    train_model = RepLBUNetWrapper(model).cuda()

    print('#----------Training Start----------#')
    min_value = 999
    step = 0

    for epoch in range(1, config.epochs + 1):
        torch.cuda.empty_cache()

        # [修改点3] 关键修改：直接显式调用，不使用 call_train_func
        # 这样确保 writer 对象被正确传递进去，不会变成 None
        step = train_one_epoch(
            train_loader, 
            train_model, 
            criterion, 
            optimizer, 
            scheduler,
            epoch, 
            step, 
            logger, 
            config, 
            writer  # <--- 明确传入 writer
        )
        

        # 验证
        if epoch % config.val_interval == 0:
            value = val_one_epoch(
                val_loader, 
                train_model, 
                criterion,
                epoch, 
                logger, 
                config
            )
            # value_1 = val_one_epoch(
            #     train_loader, 
            #     train_model, 
            #     criterion,
            #     epoch, 
            #     logger, 
            #     config
            # )

            # 保存最佳模型
            if value < min_value:
                # 保存原始模型权重 (model.state_dict) 而不是 wrapper
                torch.save(model.state_dict(), os.path.join(checkpoint_dir, 'best.pth'))
                min_value = value
                print(f"New best model saved at epoch {epoch} with score {value:.4f}")

    print('#----------Finished Training----------#')
    writer.close()

    # ==========================================
    # [修改点4] 训练结束后自动执行重参数化导出
    # ==========================================
    print('#----------Exporting Deploy Model----------#')
    try:
        best_path = os.path.join(checkpoint_dir, 'best.pth')
        if os.path.exists(best_path):
            print(f"Loading best weights from {best_path}...")
            # 加载最佳权重
            model.load_state_dict(torch.load(best_path))
            
            # 切换到 CPU 进行融合 (省显存，且方便)
            model.cpu()
            model.eval()
            
            print("Switching to deploy mode (Fusing BN)...")
            # 调用我们在 Pico_rep_unet.py 中定义的融合方法
            model.switch_to_deploy()
            
            deploy_params = sum(p.numel() for p in model.parameters())
            print(f"Fused Model Params: {deploy_params / 1e6:.6f}M")
            
            deploy_path = os.path.join(checkpoint_dir, 'best_deploy.pth')
            torch.save(model.state_dict(), deploy_path)
            print(f"Deploy model successfully saved to: {deploy_path}")
        else:
            print("best.pth not found, skip export.")
    except Exception as e:
        # 打印详细错误以防万一
        import traceback
        traceback.print_exc()
        print(f"Export failed: {e}")


if __name__ == '__main__':
    main(setting_config)