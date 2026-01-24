from torchvision import transforms
from utils import *
from datetime import datetime

class setting_config:
    network = 'lbunet'
    model_config = {
        'num_classes': 1, 
        'input_channels': 3, 
        'c_list': [8,16,24,32,48,64], 
        'bridge': True,
        'gt_ds': True,
    }

    datasets = 'isic18' 
    if datasets == 'isic18':
        data_path = '/data/dsj/mwg/data_isic1718/isic2018/'
    elif datasets == 'isic17':
        data_path = '/data/dsj/mwg/data_isic1718/isic2017/'
    elif datasets == 'BUSI':
        data_path = '/data1/xujiahao/Project/LB-UNet/data/Dataset_BUSI_with_GT/'
        
    else:
        raise Exception('datasets in not right!')
    # Loss 和 参数配置
    # 注意：确保 utils.py 中导入了 GT_BceDiceLoss (如果未定义需要补充)
    
    
    
    criterion = GT_BceDiceLoss(wb=1, wd=1) 
    # 暂时假设 criterion 在 train.py 中初始化或在此处有定义
    
    # criterion = GT_AdaptiveRegionSpecificDice(
    #     region_size= 32,
    #     weights=(0.5,0.5)
    # ).cuda()
    
    num_classes = 1
    input_size_h = 256
    input_size_w = 256
    input_channels = 3
    distributed = False
    gpu_id = '7' 
    batch_size = 8
    epochs = 500
    seed = 42
    num_workers = 16
    
    work_dir = 'results_split_random_True_datasetSplit/' + network + '_new_Test__' + datasets + '_' + datetime.now().strftime('%Y%m%d_%H%M%S') + '/'

    print_interval = 20
    val_interval = 1 
    save_interval = 5
    threshold = 0.5

    # ---------------- CRITICAL CHANGE: RESIZE FIRST ----------------
    # 1. Resize (PIL -> PIL, Fast)
    # 2. Augment (PIL -> PIL, Fast)
    # 3. ToTensor (PIL -> Tensor [0,1])
    # 4. Normalize (Tensor -> Tensor)
    train_transformer = transforms.Compose([
        myResize(input_size_h, input_size_w),  # 最先执行！
        myRandomHorizontalFlip(p=0.5),
        myRandomVerticalFlip(p=0.5),
        myRandomRotation(p=0.5, degree=[0, 360]),
        myToTensor(),
        myNormalize(datasets, train=True)
    ])
    
    test_transformer = transforms.Compose([
        myResize(input_size_h, input_size_w),
        myToTensor(),
        myNormalize(datasets, train=False)
    ])

    opt = 'AdamW'
    lr = 5e-3
    betas = (0.9, 0.999)
    eps = 1e-8
    weight_decay = 1e-2
    amsgrad = False
    
    sch = 'CosineAnnealingLR'
    T_max = 100
    eta_min = 1e-5
    last_epoch = -1