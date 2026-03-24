import os
from PIL import Image
import numpy as np

# 设置文件夹路径
input_folder = r"E:\DDPMCVPR\WHUMSEdate\NewMask"  # 原始掩码图像的文件夹

output_folder = r"E:\DDPMCVPR\WHUMSEdate\NewMask二值"  # 处理后图像的保存文件夹

# 创建输出文件夹
os.makedirs(output_folder, exist_ok=True)

# 遍历输入文件夹中的所有图像文件
for filename in os.listdir(input_folder):
    if filename.endswith(".png"):
        # 打开图像
        img_path = os.path.join(input_folder, filename)
        img = Image.open(img_path).convert('L')  # 转换为灰度图像

        # 将图像转换为numpy数组
        img_array = np.array(img)

        # 将灰度值转为二值化，阈值设置为128
        binary_array = np.where(img_array > 150, 255, 0)

        # 将处理后的数组转换为图像
        binary_img = Image.fromarray(binary_array.astype(np.uint8))

        # 保存处理后的图像到输出文件夹
        output_path = os.path.join(output_folder, filename)
        binary_img.save(output_path)

        print(f"已处理并保存: {filename}")

print("全部处理完成！")
