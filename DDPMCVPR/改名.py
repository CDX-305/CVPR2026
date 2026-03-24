import os


def rename_images(directory):
    """
    Rename all files in the directory from 'x_RGB.png' to 'x.png'.

    Args:
        directory (str): The path to the directory containing the images.
    """
    for filename in os.listdir(directory):
        # 检查文件是否以"_RGB.png"结尾
        if filename.endswith("_RGB.png"):
            # 分离文件名和扩展名
            name, ext = os.path.splitext(filename)
            # 去掉文件名中的"_RGB"
            new_name = name.replace("_RGB", "") + ext
            # 构造完整路径
            old_path = os.path.join(directory, filename)
            new_path = os.path.join(directory, new_name)
            # 重命名文件
            os.rename(old_path, new_path)
            print(f"Renamed: {filename} -> {new_name}")


# 使用示例
directory_path = r"E:\Hi-CNA dataset\RGB-NIR\val\image2\掩码128"  # 替换为你的文件夹路径
rename_images(directory_path)
