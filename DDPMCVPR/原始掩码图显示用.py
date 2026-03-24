from PIL import Image
import matplotlib.pyplot as plt
import numpy as np

# 打开图像
mask_image = Image.open(r"F:\深度估计数据集\FastDepth-main\data\nyu2_train\basement_0001a_out\12.png")

# 转换为数组进行检查
mask_array = np.array(mask_image)

# 显示掩码图像
plt.imshow(mask_array, cmap='gray')
plt.title("Mask Image")
plt.show()

# 检查掩码图像中的唯一像素值（是否有0以外的值）
unique_values = np.unique(mask_array)
print(f"Unique pixel values in mask: {unique_values}")
