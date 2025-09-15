import scipy.io
from scipy import io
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


'# Load data'
Data_path = Path('C:\\Users\\com\\Desktop\\pytorch\\CWRU\\Data')
path = Data_path / 'Normal'


df_all = get_df_all(path, segment_length=5120, normalize=False)
df_all_2 = get_df_all(path, segment_length=512, normalize=False)

features = df_all.columns[2:]
target = 'label'


x = df_all.to_numpy()
x = x[:,2:]
x = np.array(x,dtype=np.float64)

#sample 단위로 정규화
scaler = MinMaxScaler()

x = x.reshape(len(x),-1,1)

for i in range(len(x)):
    x[i] = scaler.fit_transform(x[i])

x = x.reshape(len(x),-1)

x_2 = x[5212:5686]
x_3 = x[4737:5212]
x_4 = x[3787:4263]

np.max(x_2)
np.min(x_2)

x_sum = np.concatenate([x_2,x_3,x_4])
y = np.full((1657,),0)

np.save('D:\\Data\\CWRU\\not_normalize\\1024\\N\\N_x.npy', x)
np.save('D:\\Data\\CWRU\\not_normalize\\1024\\N\\N_y.npy', y)

x=np.load('D:\\Data\\CWRU\\not_normalize\\10240\\N\\N_x.npy')
y=np.load('D:\\Data\\CWRU\\normalize\\1024\\12k_DE_7\\o14_y.npy')



'# overlap data 만들기'

oneD_x = x.reshape(-1,1)

overlap_x = []

for i in range(1313):
    a = oneD_x[0+(1280*i):5120+(1280*i)]

    overlap_x.append(a)

overlap_x = np.vstack(overlap_x)
overlap_x = overlap_x.reshape(-1,5120)

y = np.full((len(overlap_x),),0)

np.save('D:\\Data\\CWRU\\not_normalize\\5120\\Overlap_N_75\\N_x.npy', overlap_x)
np.save('D:\\Data\\CWRU\\not_normalize\\5120\\Overlap_N_75\\N_y.npy', y)

np.min(overlap_x)




# ex = Long_Lincls().to(device)
#
# summary(ex, (1,10240,1))



