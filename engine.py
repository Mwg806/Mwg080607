import numpy as np
from tqdm import tqdm
import torch
from torch.cuda.amp import autocast as autocast
from sklearn.metrics import confusion_matrix
# from utils import save_imgs

# ===================================================
# [修改区域] 训练函数：适配单输出模型
# ===================================================
def train_one_epoch(train_loader, model, criterion, optimizer, scheduler, epoch, step, logger, config, writer):
    model.train() 
    loss_list = []

    # 直接遍历，不需要 enumerate(pbar) 这种双重包装，保持简单
    for iter, data in enumerate(train_loader):
        step += 1
        optimizer.zero_grad()
        
        # [修改点 1] 数据解包：只取 images, targets (移除 points)
        images, targets = data
        
        images = images.cuda(non_blocking=True).float()
        targets = targets.cuda(non_blocking=True).float()
        # [修改点 2] 移除 points 的 cuda 处理
        
        # [修改点 3] 模型前向：只接收一个输出
        # 原代码: gt_pre, key_points, out = model(images)
        out = model(images)

        loss = criterion(out, targets)

        loss.backward()
        optimizer.step()
        
        loss_list.append(loss.item())
        now_lr = optimizer.param_groups[0]['lr'] # 修正获取 lr 的方式

        writer.add_scalar('loss', loss.item(), global_step=step)

        if iter % config.print_interval == 0:
            log_info = f'train: epoch {epoch}, iter:{iter}, loss: {np.mean(loss_list):.4f}, lr: {now_lr}'
            print(log_info)
            logger.info(log_info)
            
    scheduler.step() 
    return step

# ===================================================
# [禁区] 验证函数：保持论文原版，一个字都别改！
# ===================================================
def val_one_epoch(test_loader, model, criterion, epoch, logger, config):
    model.eval()
    total_miou = 0.0
    total = 0
    gt_list = []
    pred_list = []
    with torch.no_grad():
        for data in tqdm(test_loader):
            img, msk = data
            img, msk = img.cuda(non_blocking=True).float(), msk.cuda(non_blocking=True).float()

            # [关键] 这里期待 3 个返回值，我们的 Wrapper 会负责欺骗它
            gt_pre, key_points, out = model(img)
        

            gts = msk.squeeze(1).cpu().detach().numpy()
            preds = out.squeeze(1).cpu().detach().numpy()
            gt_list.append(gts)
            pred_list.append(preds)
            preds = np.array(preds).reshape(-1)
            gts = np.array(gts).reshape(-1)

            y_pre = np.where(preds>=config.threshold, 1, 0)
            y_true = np.where(gts>=0.5, 1, 0)


            smooth = 1e-5
            intersection = (y_pre & y_true).sum()
            union = (y_pre | y_true).sum()
            miou = (intersection + smooth) / (union + smooth)
            
            total_miou += miou
            total += 1
            
    total_miou = total_miou / total
    pred_list = np.array(pred_list).reshape(-1)
    gt_list = np.array(gt_list).reshape(-1)

    # [注意] 论文这里硬编码了 0.5，所以我们的模型输出必须是 Sigmoid 后的概率
    y_pre = np.where(pred_list>=0.5, 1, 0)
    y_true = np.where(gt_list>=0.5, 1, 0)
    confusion = confusion_matrix(y_true, y_pre)
    TN, FP, FN, TP = confusion[0,0], confusion[0,1], confusion[1,0], confusion[1,1] 

    accuracy = float(TN + TP) / float(np.sum(confusion)) if float(np.sum(confusion)) != 0 else 0
    sensitivity = float(TP) / float(TP + FN) if float(TP + FN) != 0 else 0
    specificity = float(TN) / float(TN + FP) if float(TN + FP) != 0 else 0
    f1_or_dsc = float(2 * TP) / float(2 * TP + FP + FN) if float(2 * TP + FP + FN) != 0 else 0

    log_info = f'val epoch: {epoch}, miou: {total_miou}, f1_or_dsc: {f1_or_dsc}'
    print(log_info)
    logger.info(log_info)
    return - (total_miou + f1_or_dsc)

# [禁区] 测试函数：保持论文原版
def test_one_epoch(test_loader, model, criterion, logger, config, path, test_data_name=None):
    model.eval()
    gt_list = []
    pred_list = []
    total_miou = 0.0
    total = 0
    with torch.no_grad():
        for i, data in enumerate(tqdm(test_loader)):
            img, msk = data
            img, msk = img.cuda(non_blocking=True).float(), msk.cuda(non_blocking=True).float()

            gt_pre, key_points, out = model(img)

            msk = msk.squeeze(1).cpu().detach().numpy()
            out = out.squeeze(1).cpu().detach().numpy()

            gt_list.append(msk)
            pred_list.append(out)
            
            y_pre = np.where(out>=config.threshold, 1, 0)
            y_true = np.where(msk>=0.5, 1, 0)

            smooth = 1e-5
            intersection = (y_pre & y_true).sum()
            union = (y_pre | y_true).sum()
            miou = (intersection + smooth) / (union + smooth)

            total_miou += miou
            total += 1

            # if i % config.save_interval == 0:
                # kp1, kp2, kp3, kp4, kp5, kp6, kp7, kp8, kp9, kp10, kp11, kp12 = key_points
                # gt1, gt2, gt3, gt4, gt5 = gt_pre
                # save_imgs(img, msk, out, key_points, gt_pre, i, config.work_dir + 'outputs/' + 'ISIC2017' + '/', config.datasets, config.threshold, test_data_name=test_data_name)

        total_miou = total_miou / total

        pred_list = np.array(pred_list).reshape(-1)
        gt_list = np.array(gt_list).reshape(-1)

        y_pre = np.where(pred_list>=0.5, 1, 0)
        y_true = np.where(gt_list>=0.5, 1, 0)
        confusion = confusion_matrix(y_true, y_pre)
        TN, FP, FN, TP = confusion[0,0], confusion[0,1], confusion[1,0], confusion[1,1] 

        accuracy = float(TN + TP) / float(np.sum(confusion)) if float(np.sum(confusion)) != 0 else 0
        sensitivity = float(TP) / float(TP + FN) if float(TP + FN) != 0 else 0
        specificity = float(TN) / float(TN + FP) if float(TN + FP) != 0 else 0
        f1_or_dsc = float(2 * TP) / float(2 * TP + FP + FN) if float(2 * TP + FP + FN) != 0 else 0
        
        log_info = f'test of best model, miou: {total_miou}, f1_or_dsc: {f1_or_dsc}'
        print(log_info)
        # logger.info(log_info)