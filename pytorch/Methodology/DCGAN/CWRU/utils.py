import os.path
import numpy as np
import torch
import glob
import time
import random
import pandas as pd
from scipy.signal import savgol_filter
from torch.utils.data import Dataset,DataLoader
from sklearn.preprocessing import LabelEncoder,MinMaxScaler,OneHotEncoder,MaxAbsScaler

"""
Dataset 전처리 및 plot 관련
"""


def Data_load(data_path,x_data,y_data):
    path_x = os.path.join(data_path, x_data +'.npy')
    path_y = os.path.join(data_path, y_data +'.npy')

    x = np.load(path_x, allow_pickle=True)
    y = np.load(path_y, allow_pickle=True)

    np.random.seed(42)
    np.random.shuffle(x)

    x = x[:]
    y = y[:]

    return x,y

#for imbalance
def Data_sampling(normal_path,faults_path,x, y, imbal_ratio,split_ratio):

    N_x, N_y = Data_load(normal_path, 'N_x', 'N_y')

    for i in range(len(x)):
        locals()[f'{x[i]}'], locals()[f'{y[i]}'] = Data_load(faults_path, f'{x[i]}', f'{y[i]}')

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
        locals()[f'tr_mi_{x[i]}'], locals()[f'tr_mi_{y[i]}'] = locals()[f'{x[i]}'][:mi_tr_size], locals()[f'{y[i]}'][
                                                                                                 :mi_tr_size]
        sum_tr_mi_x.append(locals()[f'tr_mi_{x[i]}']), sum_tr_mi_y.append(locals()[f'tr_mi_{y[i]}'])

    sum_tr_mi_x = np.vstack(sum_tr_mi_x)
    sum_tr_mi_y = np.concatenate(sum_tr_mi_y)

    # Te data ===========================================
    Te_N_x, Te_N_y = N_x[mj_tr_size:], N_y[mj_tr_size:]

    sum_te_mi_x = []
    sum_te_mi_y = []

    for i in range(len(x)):
        locals()[f'te_mi_{x[i]}'], locals()[f'te_mi_{y[i]}'] = locals()[f'{x[i]}'][mi_tr_size:mi_tr_size + mi_te_size] \
            , locals()[f'{y[i]}'][mi_tr_size:mi_tr_size + mi_te_size]

        sum_te_mi_x.append(locals()[f'te_mi_{x[i]}']), sum_te_mi_y.append(locals()[f'te_mi_{y[i]}'])

    sum_te_mi_x = np.vstack(sum_te_mi_x)
    sum_te_mi_y = np.concatenate(sum_te_mi_y)

    Tr_x, Tr_y = np.concatenate([Tr_N_x, sum_tr_mi_x]), np.concatenate([Tr_N_y, sum_tr_mi_y])
    Te_x, Te_y = np.concatenate([Te_N_x, sum_te_mi_x]), np.concatenate([Te_N_y, sum_te_mi_y])

    return Tr_x, Tr_y, Te_x, Te_y


if __name__ == "__main__":
    data_path = 'D:\\Data\\signal_data\\array\\normalization\\10240'

    Tr_x, Tr_y, Te_x, Te_y = Data_sampling(7, data_path, 1000, 100, 100)

    ex = np.where(Tr_y==1)

    Gan_tr_x = Tr_x[ex]
