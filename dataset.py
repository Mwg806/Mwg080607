from torch.utils.data import Dataset
import os
from PIL import Image

class NPY_datasets(Dataset):
    def __init__(self, path_Data, config, train=True):
        super(NPY_datasets, self)
        self.status = train
        self.config = config
        if train:
            self.images_list = sorted(os.listdir(path_Data+'train/images/'))
            self.masks_list = sorted(os.listdir(path_Data+'train/masks/'))
            # self.points_list = sorted(os.listdir(path_Data+'train/points_boundary2/'))
            self.path_Data = path_Data + 'train/'
            self.transformer = config.train_transformer
        else:
            self.images_list = sorted(os.listdir(path_Data+'val/images/'))
            self.masks_list = sorted(os.listdir(path_Data+'val/masks/'))
            self.path_Data = path_Data + 'val/'
            self.transformer = config.test_transformer
        
    def __getitem__(self, indx):
        if self.status:
            img_path = self.path_Data + 'images/' + self.images_list[indx]
            mask_path = self.path_Data + 'masks/' + self.masks_list[indx]
            # points_path = self.path_Data + 'points_boundary2/' + self.points_list[indx]
            
            # 使用 PIL 读取，保持轻量
            img = Image.open(img_path).convert('RGB')
            msk = Image.open(mask_path).convert('L')
            # pnt = Image.open(points_path).convert('L')
            
            # 在 Transform 中处理 Resize 和 Tensor 转换
            img, msk = self.transformer((img, msk))
            return img, msk
        else:
            img_path = self.path_Data + 'images/' + self.images_list[indx]
            mask_path = self.path_Data + 'masks/' + self.masks_list[indx]
            
            img = Image.open(img_path).convert('RGB')
            msk = Image.open(mask_path).convert('L')
            
            img, msk = self.transformer((img, msk))
            return img, msk

    def __len__(self):
        return len(self.images_list)