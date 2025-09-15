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
import load.Data_load as load

def Load_data(type,sig_len):

    '# Load data'
    Data_path = Path('C:\\Users\\com\\Desktop\\pytorch\\CWRU\\Data')
    path = Data_path / type


    df_all = get_df_all(path, segment_length=sig_len, normalize=False)
    features = df_all.columns[2:]
    target = 'label'

    x = df_all.to_numpy()
    x = x[:,2:]
    x = np.array(x,dtype=np.float64)

    return x
def scaler_(sig):
    #sample 단위로 정규화
    scaler = MinMaxScaler()

    sig = sig.reshape(len(sig),-1,1)

    for i in range(len(sig)):
        sig[i] = scaler.fit_transform(sig[i])

    sig = sig.reshape(len(sig),-1)

    return sig
def Overlap(x,overlap_ratio):
    oneD_x = x.reshape(-1,1)

    overlap_x = []


    for i in range(int((len(oneD_x)-len(x[0]))/(len(x[0])*overlap_ratio)+1)):
        a = oneD_x[0+((int(len(x[0])*overlap_ratio))*i):len(x[0])+((int(len(x[0])*overlap_ratio))*i)]

        overlap_x.append(a)

    overlap_x = np.vstack(overlap_x)
    overlap_x = overlap_x.reshape(-1,len(x[0]))

    return overlap_x
def make_y(x,label):
    y = np.full((len(x),), label)

    return y

x = Load_data('Normal', 10240)
x = scaler_(x)
overlap_x = Overlap(x, 1/2)
y = make_y(overlap_x,0)


x_2 = x[529:573]
x_3 = x[353:397]
x_4 = x[441:485]

np.min(overlap_x)
np.min(x_2)

x_sum = np.concatenate([x_2,x_3])
y = np.full((1657,),0)


'# overlap data 만들기'

y = np.full((len(overlap_x),),0)


np.save('D:\\Data\\CWRU\\normalize\\10240\\Overlap_N_50\\N_x.npy', overlap_x)
np.save('D:\\Data\\CWRU\\normalize\\10240\\Overlap_N_50\\N_y.npy', y)

np.save('D:\\Data\\CWRU\\not_normalize\\1024\\N\\N_x.npy', x)
np.save('D:\\Data\\CWRU\\not_normalize\\1024\\N\\N_y.npy', y)


x=np.load('D:\\Data\\CWRU\\not_normalize\\10240\\N\\N_x.npy')
y=np.load('D:\\Data\\CWRU\\not_normalize\\10240\\N\\N_y.npy')

np.min(overlap_x)
