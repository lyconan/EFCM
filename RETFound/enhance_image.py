from PIL import Image, ImageEnhance, ImageFilter, ImageDraw
import random
import os
import shutil
from tqdm import tqdm

def enhance_image(image_path, output_dir):
    # 打开图像
    image = Image.open(image_path)
    
    # 调整亮度
    brightness_factors = [0.5, 0.7, 1.3, 1.5]
    for factor in brightness_factors:
        enhancer = ImageEnhance.Brightness(image)
        enhanced_image = enhancer.enhance(factor)
        save_path = output_dir + "_brightness_{}.png".format(factor)
        enhanced_image.save(save_path)
    
    # 调整对比度
    contrast_factors = [0.5, 0.8, 1.2, 1.5]
    for factor in contrast_factors:
        enhancer = ImageEnhance.Contrast(image)
        enhanced_image = enhancer.enhance(factor)
        save_path = output_dir + "_contrast_{}.png".format(factor)
        enhanced_image.save(save_path)
    
    # 调整饱和度
    color_factors = [0.5, 0.8, 1.2, 1.5]
    for factor in color_factors:
        enhancer = ImageEnhance.Color(image)
        enhanced_image = enhancer.enhance(factor)
        save_path = output_dir + "_color_{}.png".format(factor)
        enhanced_image.save(save_path)
    
    # 调整锐度
    sharpness_factors = [0.5, 0.8, 1.2, 1.5]
    for factor in sharpness_factors:
        enhancer = ImageEnhance.Sharpness(image)
        enhanced_image = enhancer.enhance(factor)
        save_path = output_dir + "_sharpness_{}.png".format(factor)
        enhanced_image.save(save_path)
    
    # 高斯模糊
    blur_radii = [1, 2, 3]
    for radius in blur_radii:
        blur_filter = ImageFilter.GaussianBlur(radius=radius)
        blurred_image = image.filter(blur_filter)
        save_path = output_dir + "_blur_{}.png".format(radius)
        blurred_image.save(save_path)

    # 翻转图像
    flipped_images = [image.transpose(Image.FLIP_LEFT_RIGHT), 
                  image.transpose(Image.FLIP_TOP_BOTTOM)]
    flip_names = ['L_R', 'T_B']
    for i in range(len(flipped_images)):
        flipped_image = flipped_images[i]
        flip_name = flip_names[i]
        save_path = output_dir + "_flip_{}.png".format(flip_name)
        flipped_image.save(save_path)
    
    # 旋转图像
    rotated_angles = [-45, -30, -15, 15, 30, 45]
    for angle in rotated_angles:
        rotated_image = image.rotate(angle)
        save_path = output_dir + "_rotate_{}.png".format(angle)
        rotated_image.save(save_path)

    # 添加噪声
    noise_levels = [0.05, 0.1]
    for level in noise_levels:
        draw = ImageDraw.Draw(image)
        for x in range(image.width):
            for y in range(image.height):
                if random.random() < level:
                    draw.point((x, y), fill=(random.randint(0, 255),
                                             random.randint(0, 255),
                                             random.randint(0, 255)))
        save_path = output_dir + "_noise_{}.png".format(level)
        image.save(save_path)

if __name__ == '__main__':
    root_path="./data/Glaucoma/Glaucoma_images/test_processed"
    out_path="./data/Glaucoma/Glaucoma_enhance_images/test_processed"
    if not os.path.exists(out_path):
        os.makedirs(out_path)
    # 获取文件夹中的所有文件
    file_list = os.listdir(root_path)
    for file_name in tqdm(file_list):
        # 构建完整的文件路径
        image_path = os.path.join(root_path, file_name)
        save_path = os.path.join(out_path, file_name[:-4])
        enhance_image(image_path, save_path)
        shutil.copy(image_path, os.path.join(out_path, file_name))

    # import os
    # import shutil
    # # 源文件夹路径
    # src_dir = "./data/Glaucoma/Glaucoma_1/test"
    # # 目标文件夹路径
    # dst_dir = "./data/Glaucoma/Glaucoma_images/test_processed"
    # if not os.path.exists(dst_dir):
    #     os.makedirs(dst_dir)
    # # 遍历源文件夹下的所有子文件夹
    # for subdir in os.listdir(src_dir):
    #     # 构造子文件夹的完整路径
    #     sub_src_dir = os.path.join(src_dir, subdir)
    #     # 遍历每个子文件夹下的所有文件
    #     for file in os.listdir(sub_src_dir):
    #         # 构造文件的完整路径
    #         src_file = os.path.join(sub_src_dir, file)
    #         # 构造文件复制后的新名称
    #         dst_file = os.path.join(dst_dir, "{}_{}".format(subdir, file))
    #         # 复制文件到目标文件夹，并重命名文件
    #         shutil.copyfile(src_file, dst_file)
