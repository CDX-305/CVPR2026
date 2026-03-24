import os
from PIL import Image
import numpy as np

# 定义源文件夹和目标文件夹路径
source_folder = "F:\\变化检测模型代码\\Siam-NestedUNet-master\\CNA\\val\\change"  # 原始掩码文件夹
target_folder = "F:\\变化检测模型代码\\Siam-NestedUNet-master\\CNA\\val\\OUT"  # 新建的目标文件夹

# 如果目标文件夹不存在，创建它
os.makedirs(target_folder, exist_ok=True)

# 遍历源文件夹中的所有掩码图像文件
for filename in os.listdir(source_folder):
    if filename.endswith(".png"):  # 确保是PNG文件
        # 构建图像路径并打开
        img_path = os.path.join(source_folder, filename)
        mask_image = Image.open(img_path)

        # 转换为 numpy 数组
        mask_array = np.array(mask_image)

        # 将所有非零像素设置为 255，保持 0 为黑色
        mask_array[mask_array > 0] = 255

        # 转换回 Image 并保存
        enhanced_mask_image = Image.fromarray(mask_array)
        target_path = os.path.join(target_folder, filename.replace('.png', '.png'))  # 保持为PNG格式
        enhanced_mask_image.save(target_path, "PNG")

        print(f"{filename} 已转换为可见黑白并保存到 {target_path}")

print("所有掩码图像已处理并保存！")
