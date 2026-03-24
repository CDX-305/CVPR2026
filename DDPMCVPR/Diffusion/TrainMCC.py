
import os
from typing import Dict

import torch
import torch.optim as optim
from tqdm import tqdm
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import CIFAR10
from torchvision.utils import save_image

from Diffusion.DiffusionMCC import GaussianDiffusionSampler, GaussianDiffusionTrainer
from Diffusion.Model import UNet
from Scheduler import GradualWarmupScheduler
import os
from PIL import Image
from torch.utils.data import Dataset, DataLoader
#import torchvision.transforms as transforms

class MyImageDataset(Dataset):
    def __init__(self, img_dir, transform=None):
        self.img_dir = img_dir
        self.transform = transform
        self.image_files = [f for f in os.listdir(img_dir) if f.endswith('.png')]

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_path = os.path.join(self.img_dir, self.image_files[idx])
        image = Image.open(img_path)

        # 如果图像有四个通道（前三个通道是RGB，第四个通道是掩码）
        if image.mode != 'RGBA':
            raise ValueError(f"Expected RGBA image but got {image.mode} image for {img_path}")

        if self.transform:
            image = self.transform(image)

        return image

# 定义你的 transform，注意这里是四个通道的Normalize
transform = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    # 对四通道图像的归一化操作，前三个通道是RGB，第四个通道是掩码（不需要归一化）
    transforms.Normalize((0.5, 0.5, 0.5, 0.0), (0.5, 0.5, 0.5, 1.0)),
])

# 数据集路径（拼接后的128图像文件夹）

img_dir ='/home/cdx/DDPM-PJ/128/pingj'


def trainMCC(modelConfig: Dict):
    device = torch.device(modelConfig["device"])
    # dataset
    # dataset = CIFAR10(
    #     root='./CIFAR10', train=True, download=True,
    #     transform=transforms.Compose([
    #         transforms.RandomHorizontalFlip(),
    #         transforms.ToTensor(),
    #         transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    #     ]))
    # 创建自定义数据集实例
    dataset = MyImageDataset(img_dir=img_dir, transform=transform)
    dataloader = DataLoader(
        dataset, batch_size=modelConfig["batch_size"], shuffle=True, num_workers=4, drop_last=True, pin_memory=True)

    # model setup
    net_model = UNet(T=modelConfig["T"], ch=modelConfig["channel"], ch_mult=modelConfig["channel_mult"], attn=modelConfig["attn"],
                     num_res_blocks=modelConfig["num_res_blocks"], dropout=modelConfig["dropout"]).to(device)
    if modelConfig["training_load_weight"] is not None:
        net_model.load_state_dict(torch.load(os.path.join(
            modelConfig["save_weight_dir"], modelConfig["training_load_weight"]), map_location=device))
    optimizer = torch.optim.AdamW(
        net_model.parameters(), lr=modelConfig["lr"], weight_decay=1e-4)
    cosineScheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer=optimizer, T_max=modelConfig["epoch"], eta_min=0, last_epoch=-1)
    warmUpScheduler = GradualWarmupScheduler(
        optimizer=optimizer, multiplier=modelConfig["multiplier"], warm_epoch=modelConfig["epoch"] // 10, after_scheduler=cosineScheduler)
    trainer = GaussianDiffusionTrainer(
        net_model, modelConfig["beta_1"], modelConfig["beta_T"], modelConfig["T"]).to(device)

    # start training
    for e in range(modelConfig["epoch"]):
        e=e
        with tqdm(dataloader, dynamic_ncols=True) as tqdmDataLoader:
            for images in tqdmDataLoader:
                # train
                optimizer.zero_grad()
                x_0 = images.to(device)
                loss = trainer(x_0,e).sum() / 1000.
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    net_model.parameters(), modelConfig["grad_clip"])
                optimizer.step()
                tqdmDataLoader.set_postfix(ordered_dict={
                    "epoch": e,
                    "loss: ": loss.item(),
                    "img shape: ": x_0.shape,
                    "LR": optimizer.state_dict()['param_groups'][0]["lr"]
                })
        warmUpScheduler.step()
        torch.save(net_model.state_dict(), os.path.join(
            modelConfig["save_weight_dir"], 'ckpt_' + str(e) + "_.pt"))


def eval(modelConfig: Dict):
    # load model and evaluate
    with torch.no_grad():
        device = torch.device(modelConfig["device"])
        model = UNet(T=modelConfig["T"], ch=modelConfig["channel"], ch_mult=modelConfig["channel_mult"], attn=modelConfig["attn"],
                     num_res_blocks=modelConfig["num_res_blocks"], dropout=0.)
        ckpt = torch.load(os.path.join(
            modelConfig["save_weight_dir"], modelConfig["test_load_weight"]), map_location=device)
        model.load_state_dict(ckpt)
        print("model load weight done.")
        model.eval()
        sampler = GaussianDiffusionSampler(
            model, modelConfig["beta_1"], modelConfig["beta_T"], modelConfig["T"]).to(device)

        total_images = 8000  # 总共需要生成的图像数量
        generated_images = 5700  # 已生成图像计数
        while generated_images < total_images:
            # Generate batch_size images at a time
            batch_size = modelConfig["batch_size"]
            images_to_generate = min(batch_size, total_images - generated_images)
            # Sampled from standard normal distribution
            noisyImage = torch.randn(
                size=[modelConfig["batch_size"], 3, 128, 128], device=device)
            saveNoisy = torch.clamp(noisyImage * 0.5 + 0.5, 0, 1)

            save_image(saveNoisy, os.path.join(
                modelConfig["sampled_dir"], modelConfig["sampledNoisyImgName"]), nrow=modelConfig["nrow"])

            sampledImgs = sampler(noisyImage)
            sampledImgs = sampledImgs * 0.5 + 0.5  # [0 ~ 1]

            save_image(sampledImgs, os.path.join(
                modelConfig["sampled_dir"],  modelConfig["sampledImgName"]), nrow=modelConfig["nrow"])
            # 保存单独的每张图像
            for idx, img in enumerate(sampledImgs):
                single_img_path = os.path.join(modelConfig["sampled_dir"], f'single_image_{generated_images + idx}.png')
                save_image(img.unsqueeze(0), single_img_path)  # unsqueeze(0) 加入批次维度

            # 更新生成图像计数
            generated_images += images_to_generate
