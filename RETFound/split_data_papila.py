import os
import shutil
import pandas as pd
from sklearn.model_selection import train_test_split

def split_val(csv_path='', source_path='', target_path='', seed=1):
    list_ = pd.read_csv(csv_path)
    noDR = list_.loc[list_['Diagnosis']==0, 'Patient ID']
    mildDR = list_.loc[list_['Diagnosis']==1, 'Patient ID']
    moderateDR = list_.loc[list_['Diagnosis']==2, 'Patient ID']

    noDR_train, noDR_val = train_test_split(noDR, test_size=0.2,random_state=seed)
    mildDR_train, mildDR_val = train_test_split(mildDR, test_size=0.2,random_state=seed)
    moderateDR_train, moderateDR_val = train_test_split(moderateDR, test_size=0.2,random_state=seed)

    for i in noDR_train:
        shutil.copy(source_path+'/train_processed/{}.png'.format(i), target_path+'/train/a_class/{}.png'.format(i))
        
    for i in mildDR_train:
        shutil.copy(source_path+'/train_processed/{}.png'.format(i), target_path+'/train/b_class/{}.png'.format(i))
        
    for i in moderateDR_train:
        shutil.copy(source_path+'/train_processed/{}.png'.format(i), target_path+'/train/c_class/{}.png'.format(i))
        


    for i in noDR_val:
        shutil.copy(source_path+'/train_processed/{}.png'.format(i), target_path+'/val/a_class/{}.png'.format(i))
        
    for i in mildDR_val:
        shutil.copy(source_path+'/train_processed/{}.png'.format(i), target_path+'/val/b_class/{}.png'.format(i))
        
    for i in moderateDR_val:
        shutil.copy(source_path+'/train_processed/{}.png'.format(i), target_path+'/val/c_class/{}.png'.format(i))
        

def split_test(csv_path='', source_path='', target_path=''):
    list_test = pd.read_csv(csv_path)
    noDR_test = list_test.loc[list_test['Diagnosis']==0, 'Patient ID']
    mildDR_test = list_test.loc[list_test['Diagnosis']==1, 'Patient ID']
    moderateDR_test = list_test.loc[list_test['Diagnosis']==2, 'Patient ID']

    for i in noDR_test:
        shutil.copy(source_path+'/test_processed/{}.png'.format(i), target_path+'/test/a_class/{}.png'.format(i))
        
    for i in mildDR_test:
        shutil.copy(source_path+'/test_processed/{}.png'.format(i), target_path+'/test/b_class/{}.png'.format(i))
        
    for i in moderateDR_test:
        shutil.copy(source_path+'/test_processed/{}.png'.format(i), target_path+'/test/c_class/{}.png'.format(i))
        


if __name__ == '__main__':
    train_csv_path = './data/PAPILA/PAPILA_Source/train_label.csv'
    test_csv_path = './data/PAPILA/PAPILA_Source/test_label.csv'
    source_path = './data/PAPILA/PAPILA_Source'
    target_path = './data/PAPILA/PAPILA_1'
    split_val(csv_path=train_csv_path, source_path=source_path, target_path=target_path, seed=1)
    split_test(csv_path=test_csv_path, source_path=source_path, target_path=target_path)

















