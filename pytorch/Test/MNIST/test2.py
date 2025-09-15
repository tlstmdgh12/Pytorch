import scipy.io
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
import torch
from torch import nn
from torch.nn import functional as F
from torch import Tensor
from torch.utils.data import TensorDataset, DataLoader
from torch import optim
from torch.nn.modules.loss import CrossEntropyLoss
from pathlib import Path
from CWRU.helper import get_df_all, download
from CWRU.train_helper import get_dataloader, fit, validate
import CWRU.nn_model
from CWRU.data_urls import URLS
import os
import load.Data_load as load

class Args():
    normal_path = 'D:\\Data\\CWRU\\normalize\\Normal'
    de_path = 'D:\\Data\\CWRU\\normalize\\12k_DE'


x = ['B28_x','B21_x','B14_x','B7_x','I28_x','I14_x','I7_x','O21_3_x','O21_6_x',
     'O21_12_x','O14_6_x','O7_3_x','O7_6_x','O7_12_x']
y = ['B28_y','B21_y','B14_y','B7_y','I28_y','I14_y','I7_y','O21_3_y','O21_6_y',
     'O21_12_y','O14_6_y','O7_3_y','O7_6_y','O7_12_y']

imbal_ratio =1/50
split_ratio = 7 # tr/te 비율

# load data ==========
N_x, N_y = load.ONE_sample_Read_2(Args.normal_path, 'N_x', 'N_y')


for i in range(len(x)):
    locals()[f'{x[i]}'], locals()[f'{y[i]}'] = load.ONE_sample_Read_2(Args.de_path, f'{x[i]}', f'{y[i]}')


# Tr, Te, imbal ratio 설정 =========================
mj_tr_size = int((len(N_x) / 10) * split_ratio)

mi_sample_size = int(len(N_x) * imbal_ratio)
mi_tr_size = int((mi_sample_size / 10) * split_ratio)
mi_te_size = mi_sample_size - mi_tr_size


# Tr data ===========================================
Tr_N_x, Tr_N_y = N_x[:mj_tr_size], N_y[:mj_tr_size]

sum_tr_mi_x = []
sum_tr_mi_y = []

for i in range(len(x)):
    locals()[f'tr_mi_{x[i]}'], locals()[f'tr_mi_{y[i]}'] =  locals()[f'{x[i]}'][:mi_tr_size], locals()[f'{y[i]}'][:mi_tr_size]
    sum_tr_mi_x.append(locals()[f'tr_mi_{x[i]}']), sum_tr_mi_y.append(locals()[f'tr_mi_{y[i]}'])

sum_tr_mi_x = np.vstack(sum_tr_mi_x)
sum_tr_mi_y = np.concatenate(sum_tr_mi_y)


# Te data ===========================================
Te_N_x, Te_N_y = N_x[mj_tr_size:], N_y[mj_tr_size:]

sum_te_mi_x = []
sum_te_mi_y = []

for i in range(len(x)):
    locals()[f'te_mi_{x[i]}'], locals()[f'te_mi_{y[i]}'] =  locals()[f'{x[i]}'][mi_tr_size:mi_tr_size+mi_te_size] \
                                                             ,locals()[f'{y[i]}'][mi_tr_size:mi_tr_size+mi_te_size]

    sum_te_mi_x.append(locals()[f'te_mi_{x[i]}']), sum_te_mi_y.append(locals()[f'te_mi_{y[i]}'])

sum_te_mi_x = np.vstack(sum_te_mi_x)
sum_te_mi_y = np.concatenate(sum_te_mi_y)


Tr_x,Tr_y = np.concatenate([Tr_N_x,sum_tr_mi_x]), np.concatenate([Tr_N_y,sum_tr_mi_y])
Te_x,Te_y = np.concatenate([Te_N_x,sum_te_mi_x]), np.concatenate([Te_N_y,sum_te_mi_y])

print(len(Tr_y[Tr_y==11]))


'# Data preprocessing ================================================='

Data_path = Path('C:/Users/com/Desktop/pytorch/CWRU/Data')
DE_path = Data_path / 'Normal'


df_all = get_df_all(DE_path, segment_length=1024, normalize=True)
features = df_all.columns[2:]
target = 'label'

# 0~1 Normalization =======================================================

x = df_all.to_numpy()
x = x[:,2:]
x = np.array(x,dtype=np.float64)

scaler = MinMaxScaler()

x = x.reshape(len(x),-1,1)

for i in range(len(x)):
    x[i] = scaler.fit_transform(x[i])

x = x.reshape(len(x),-1)

np.max(x)


# 각 샘플 저장 =============================================================
x_2 = x[3787:4263]

y = np.full((1657,),0)

np.save('D:\\Data\\CWRU\\normalize\\Normal\\N_x.npy', x)
np.save('D:\\Data\\CWRU\\normalize\\Normal\\N_y.npy', y)


load_x, load_y = load.ONE_sample_Read_2('D:\\Data\\CWRU\\normalize\\Normal', 'N_x', 'N_y')
