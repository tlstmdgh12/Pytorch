import sys
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.io import loadmat
import glob
from sklearn.preprocessing import MinMaxScaler

# #data 이름 list로 저장
# data_list = os.listdir('C:\\Users\\com\\Desktop\\pytorch\\CWRU\\Data\\12k_FE')
#
# data_name = []
#
# for data in data_list:
#     if data.count('.') ==1:
#         name = data.split('.')[0]
#         data_name.append(name)
#     else:
#         for k in range(len(data)-1,0,-1):
#             if data[k] == '.':
#                 data_name.append(data[:k])
#                 break
#
#
# #raw data 저장
# data_pt = os.path.join('C:\\Users\\com\\Desktop\\pytorch\\CWRU\\Data\\12k_FE')
#
# sum_signal = []
#
# for i in range(len(data_name)):
#     signal = loadmat(data_pt+f'\\{data_name[i]}')
#     sum_signal.append(signal)
#
#     for idx, key in enumerate(signal):
#         if idx == 4 :
#             print(key)
#             # print(idx)
#             sig = signal[key]
#             np.save(f'D:\\Data\\CWRU\\raw_data\\12K_FE\\{data_name[i]}.npy', sig)
#
# sum_data = []
#
# path = ('D:\\Data\\CWRU\\raw_data\\12K_FE\\')
#
# for i in range(len(data_name)):
#     ex = np.load(os.path.join(path + f'{data_name[i]}.npy'))
#     sum_data.append(ex)



#단위 샘플로 저장
# x = np.load(f'D:\\Data\\CWRU\\raw_data\\12K_FE\\O21_3.npy')
#
# sig_num = int(len(x) / 5120) * 5120
#
# x = x[:sig_num]
# x = x.reshape(-1, 5120)
#
# # sample 단위로 정규화
# scaler = MinMaxScaler()
#
# x = x.reshape(len(x), -1, 1)
#
# for i in range(len(x)):
#     x[i] = scaler.fit_transform(x[i])
#
# x = x.reshape(len(x), -1)
#
# oneD_x = x.reshape(-1, 1)


def Save_sample_unit(name,sample_len,label):
    x = np.load(f'D:\\Data\\CWRU\\raw_data\\12K_FE\\{name}.npy')

    sig_num = int(len(x) / sample_len) * sample_len

    x = x[:sig_num]
    x = x.reshape(-1,sample_len)

    # sample 단위로 정규화
    # scaler = MinMaxScaler()
    #
    # x = x.reshape(len(x),-1,1)
    #
    # for i in range(len(x)):
    #     x[i] = scaler.fit_transform(x[i])
    #
    # x = x.reshape(len(x),-1)

    # oneD_x = x.reshape(-1, 1)

    # overlap 만들기
    # overlap_x = []
    #
    # for i in range(277):
    #     a = oneD_x[0 + (1280 * i): 5120 + (1280 * i)]
    #
    #     overlap_x.append(a)
    #
    # overlap_x = np.vstack(overlap_x)
    # overlap_x = overlap_x.reshape(-1, 5120)
    #
    y = np.full((len(x),),label)

    np.save(f'D:\\Data\\CWRU\\not_normalize\\5120\\12k_FE_6\\{name}_x.npy', x)
    np.save(f'D:\\Data\\CWRU\\not_normalize\\5120\\12k_FE_6\\{name}_y.npy', y)

    print(f'{name} 갯수 : {len(x+1)}')
    print(f'end {name} save')

Save_sample_unit('B7',5120,1)       #373
Save_sample_unit('I7',5120,2)       #373
Save_sample_unit('O7_3',5120,3)     #373
Save_sample_unit('B21',5120,4)      #373
Save_sample_unit('I21',5120,5)      #373
Save_sample_unit('O21_3',5120,6)    #277개

name = 'O21'

ex_y = np.load(f'D:\\Data\\CWRU\\not_normalize\\10240\\12k_FE_6\\{name}_y.npy')
ex_x = np.load(f'D:\\Data\\CWRU\\not_normalize\\10240\\12k_FE_6\\{name}_x.npy')


ex_x = np.load(f'D:\\Data\\CWRU\\normalize\\10240\\Overlap_N\\N_x.npy')
# x = x.reshape(-1,1)

overlap_x = []

# for i in range(35):
#     a = x[0 + (5120 * i):10240 + (5120 * i)]
#
#     overlap_x.append(a)

overlap_x = np.vstack(overlap_x)
overlap_x = overlap_x.reshape(-1, 10240)

y = np.full((35,),12)

np.save('D:\\Data\\CWRU\\not_normalize\\10240\\12k_FE_14\\O21_3_x.npy', overlap_x)
np.save('D:\\Data\\CWRU\\not_normalize\\10240\\12k_FE_14\\O21_3_y.npy', y)

ex = np.load('D:\\Data\\CWRU\\normalize\\10240\\12k_FE_14\\B7_x.npy')

ex.min()
ex.max()
