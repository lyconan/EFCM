
import os
import shutil

# 定义源文件夹和目标文件夹的路径
source_folder = './DatasetsSplits/NIH_ChestX-ray/all_classes'
destination_folder = './DatasetsSplits/NIH_ChestX-ray/train/all_classes'

# 创建目标文件夹（如果不存在）
if not os.path.exists(destination_folder):
    os.makedirs(destination_folder)

# 读取txt文件
with open('./DatasetsSplits/NIH_ChestX-ray/train_list.txt', 'r') as file:
    lines = file.readlines()

# 遍历每一行，提取文件名并移动文件
for line in lines:
    filename = line.split()[0]  # 获取第一列文件名
    source_path = os.path.join(source_folder, filename)
    destination_path = os.path.join(destination_folder, filename)
    
    # 使用shutil库中的move函数移动文件
    shutil.move(source_path, destination_path)

print('文件移动完成！')










