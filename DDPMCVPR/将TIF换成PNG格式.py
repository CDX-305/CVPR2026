import os
from PIL import Image

# 定义RGB图像文件夹和输出文件夹路径
input_folder = r"E:\Hi-CNA dataset\RGB-NIR\train\image2\NIR"  # 输入RGB图像文件夹
output_folder = r"E:\Hi-CNA dataset\RGB-NIR\train\image1\2NIRpng512"  # 输出的PNG文件夹

# 如果目标文件夹不存在，创建它
os.makedirs(output_folder, exist_ok=True)

# 遍历输入文件夹中的所有图像文件
for filename in os.listdir(input_folder):
    if filename.endswith(".tif"):  # 仅处理tif格式的图像
        # 打开RGB图像
        rgb_image = Image.open(os.path.join(input_folder, filename))

        # 生成输出文件名并替换扩展名为 .png
        output_filename = filename.replace('.tif', '.png')
        output_path = os.path.join(output_folder, output_filename)

        # 保存为PNG格式
        rgb_image.save(output_path, "PNG")

        print(f"{filename} 已转换并保存为 {output_filename}")

print("所有图像已成功转换并保存！")
