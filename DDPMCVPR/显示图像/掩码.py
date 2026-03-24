import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

# 定义要读取的拼接图像路径
#image_path = "E:\\纯DDPM\\DenoisingDiffusionProbabilityModel-ddpm--main\\SampledImgs\\SampledNoGuidenceImgs.png"
image_path = "/home/cdx/DDPM-PJ/WHUMCCdate/SampledNoGuidenceImgs.png"
#"E:\纯DDPM\DenoisingDiffusionProbabilityModel-ddpm--main\MCC生成 - 副本\SampledNoGuidenceImgs (2).png"
#single_image_3   SampledNoGuidenceImgs
# 打开图像
image = Image.open(image_path)

# 将图像转换为 NumPy 数组
image_array = np.array(image)

# 假设拼接后的图像是 (512, 512, 4)，前三个通道为 RGB，第四个通道为掩码
rgb_part = image_array[:, :, :3]  # RGB 部分
mask_part = image_array[:, :, 3]  # 掩码部分

# 显示 RGB 部分
plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.imshow(rgb_part)
plt.title("RGB")
plt.axis('off')  # 关闭坐标轴

# 显示掩码部分（显示为黑白图像）
plt.subplot(1, 2, 2)
plt.imshow(mask_part, cmap='gray')  # 使用灰度颜色映射显示掩码
plt.title("mask")
plt.axis('off')  # 关闭坐标轴

# 保存结果图像
output_path = "E:\\纯DDPM\\DenoisingDiffusionProbabilityModel-ddpm--main\\MSE生成\\outputMCC_result.png"
plt.savefig(output_path, format='png', bbox_inches='tight')  # 保存图像，去除多余的边界空间

# 显示结果
plt.show()
