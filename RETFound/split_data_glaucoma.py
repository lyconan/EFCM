import os
import shutil
import pandas as pd
from sklearn.model_selection import train_test_split

def split_val(source_path='', target_path='', seed=1):
    
    # 读取文件夹下的所有文件名
    with os.scandir(os.path.join(source_path, 'normal_control')) as entries:
        noDR = [entry.name for entry in entries if entry.is_file()]
    with os.scandir(os.path.join(source_path, 'early_glaucoma')) as entries:
        mildDR = [entry.name for entry in entries if entry.is_file()]
    with os.scandir(os.path.join(source_path, 'advanced_glaucoma')) as entries:
        moderateDR = [entry.name for entry in entries if entry.is_file()]

    noDR_train, noDR_test = train_test_split(noDR, test_size=0.3,random_state=seed)
    mildDR_train, mildDR_test = train_test_split(mildDR, test_size=0.3,random_state=seed)
    moderateDR_train, moderateDR_test = train_test_split(moderateDR, test_size=0.3,random_state=seed)

    for i in noDR_test:
        shutil.copy(source_path+'/normal_control/{}.png'.format(i[:-4]), target_path+'/test/a_class/{}.png'.format(i[:-4]))
        
    for i in mildDR_test:
        shutil.copy(source_path+'/early_glaucoma/{}.png'.format(i[:-4]), target_path+'/test/b_class/{}.png'.format(i[:-4]))
        
    for i in moderateDR_test:
        shutil.copy(source_path+'/advanced_glaucoma/{}.png'.format(i[:-4]), target_path+'/test/c_class/{}.png'.format(i[:-4]))


    noDR_train, noDR_val = train_test_split(noDR_train, test_size=0.2,random_state=seed)
    mildDR_train, mildDR_val = train_test_split(mildDR_train, test_size=0.2,random_state=seed)
    moderateDR_train, moderateDR_val = train_test_split(moderateDR_train, test_size=0.2,random_state=seed)


    for i in noDR_train:
        shutil.copy(source_path+'/normal_control/{}.png'.format(i[:-4]), target_path+'/train/a_class/{}.png'.format(i[:-4]))
        
    for i in mildDR_train:
        shutil.copy(source_path+'/early_glaucoma/{}.png'.format(i[:-4]), target_path+'/train/b_class/{}.png'.format(i[:-4]))
        
    for i in moderateDR_train:
        shutil.copy(source_path+'/advanced_glaucoma/{}.png'.format(i[:-4]), target_path+'/train/c_class/{}.png'.format(i[:-4]))

    for i in noDR_val:
        shutil.copy(source_path+'/normal_control/{}.png'.format(i[:-4]), target_path+'/val/a_class/{}.png'.format(i[:-4]))
        
    for i in mildDR_val:
        shutil.copy(source_path+'/early_glaucoma/{}.png'.format(i[:-4]), target_path+'/val/b_class/{}.png'.format(i[:-4]))
        
    for i in moderateDR_val:
        shutil.copy(source_path+'/advanced_glaucoma/{}.png'.format(i[:-4]), target_path+'/val/c_class/{}.png'.format(i[:-4]))
    


if __name__ == '__main__':
    source_path = './data/Glaucoma/Glaucoma_Source'
    target_path = './data/Glaucoma/Glaucoma_1'
    split_val(source_path=source_path, target_path=target_path, seed=1)

    
    
















