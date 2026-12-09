import os
import shutil
import pandas as pd
from sklearn.model_selection import train_test_split

def split_val(csv_path='', source_path='', target_path='', seed=1):
    list_ = pd.read_csv(csv_path)
    noDR = list_.loc[list_['adjudicated_dr_grade']==0, 'image_id']
    mildDR = list_.loc[list_['adjudicated_dr_grade']==1, 'image_id']
    moderateDR = list_.loc[list_['adjudicated_dr_grade']==2, 'image_id']
    severeDR = list_.loc[list_['adjudicated_dr_grade']==3, 'image_id']
    proDR = list_.loc[list_['adjudicated_dr_grade']==4, 'image_id']

    noDR_train, noDR_test = train_test_split(noDR, test_size=0.3,random_state=seed)
    mildDR_train, mildDR_test = train_test_split(mildDR, test_size=0.3,random_state=seed)
    moderateDR_train, moderateDR_test = train_test_split(moderateDR, test_size=0.3,random_state=seed)
    severeDR_train, severeDR_test = train_test_split(severeDR, test_size=0.3,random_state=seed)
    proDR_train, proDR_test = train_test_split(proDR, test_size=0.3,random_state=seed)

    for i in noDR_test:
        shutil.copy(source_path+'/train_processed/{}.png'.format(i[:-4]), target_path+'/test/a_noDR/{}.png'.format(i[:-4]))
        
    for i in mildDR_test:
        shutil.copy(source_path+'/train_processed/{}.png'.format(i[:-4]), target_path+'/test/b_mildDR/{}.png'.format(i[:-4]))
        
    for i in moderateDR_test:
        shutil.copy(source_path+'/train_processed/{}.png'.format(i[:-4]), target_path+'/test/c_moderateDR/{}.png'.format(i[:-4]))
        
    for i in severeDR_test:
        shutil.copy(source_path+'/train_processed/{}.png'.format(i[:-4]), target_path+'/test/d_severeDR/{}.png'.format(i[:-4]))
        
    for i in proDR_test:
        shutil.copy(source_path+'/train_processed/{}.png'.format(i[:-4]), target_path+'/test/e_proDR/{}.png'.format(i[:-4]))

    noDR_train, noDR_val = train_test_split(noDR_train, test_size=0.2,random_state=seed)
    mildDR_train, mildDR_val = train_test_split(mildDR_train, test_size=0.2,random_state=seed)
    moderateDR_train, moderateDR_val = train_test_split(moderateDR_train, test_size=0.2,random_state=seed)
    severeDR_train, severeDR_val = train_test_split(severeDR_train, test_size=0.2,random_state=seed)
    proDR_train, proDR_val = train_test_split(proDR_train, test_size=0.2,random_state=seed)

    for i in noDR_train:
        shutil.copy(source_path+'/train_processed/{}.png'.format(i[:-4]), target_path+'/train/a_noDR/{}.png'.format(i[:-4]))
        
    for i in mildDR_train:
        shutil.copy(source_path+'/train_processed/{}.png'.format(i[:-4]), target_path+'/train/b_mildDR/{}.png'.format(i[:-4]))
        
    for i in moderateDR_train:
        shutil.copy(source_path+'/train_processed/{}.png'.format(i[:-4]), target_path+'/train/c_moderateDR/{}.png'.format(i[:-4]))
        
    for i in severeDR_train:
        shutil.copy(source_path+'/train_processed/{}.png'.format(i[:-4]), target_path+'/train/d_severeDR/{}.png'.format(i[:-4]))
        
    for i in proDR_train:
        shutil.copy(source_path+'/train_processed/{}.png'.format(i[:-4]), target_path+'/train/e_proDR/{}.png'.format(i[:-4]))


    for i in noDR_val:
        shutil.copy(source_path+'/train_processed/{}.png'.format(i[:-4]), target_path+'/val/a_noDR/{}.png'.format(i[:-4]))
        
    for i in mildDR_val:
        shutil.copy(source_path+'/train_processed/{}.png'.format(i[:-4]), target_path+'/val/b_mildDR/{}.png'.format(i[:-4]))
        
    for i in moderateDR_val:
        shutil.copy(source_path+'/train_processed/{}.png'.format(i[:-4]), target_path+'/val/c_moderateDR/{}.png'.format(i[:-4]))
        
    for i in severeDR_val:
        shutil.copy(source_path+'/train_processed/{}.png'.format(i[:-4]), target_path+'/val/d_severeDR/{}.png'.format(i[:-4]))
        
    for i in proDR_val:
        shutil.copy(source_path+'/train_processed/{}.png'.format(i[:-4]), target_path+'/val/e_proDR/{}.png'.format(i[:-4]))

    


if __name__ == '__main__':
    train_csv_path = './data/Messidor/Messidor_Source/messidor_data.csv'
    source_path = './data/Messidor/Messidor_Source'
    target_path = './data/Messidor/Messidor_1'
    split_val(csv_path=train_csv_path, source_path=source_path, target_path=target_path, seed=1)

















