import model.structure.CNN as Cnn
import load.Data_load as load
import collections
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset
import numpy as np
from sklearn.neighbors import NearestNeighbors
from torchsummary import summary
import time
import os

def Get_minor_class(train_x,train_y,c):
    x_class = train_x[train_y == c]  #x_class -> c랑 label이 같은 데이터에서 x 데이터 추출
    y_class = train_y[train_y == c]  #y_class -> c랑 label이 같은 데이터에서 y 데이터 추출

    return x_class, y_class
    # return xclass, yclass

def G_SM1(X, y, k, n_to_sample, cl):
    # fitting the model
    nn = NearestNeighbors(n_neighbors=k, n_jobs=1)
    nn.fit(X)
    dist, ind = nn.kneighbors(X)

    # generating samples
    base_indices = np.random.choice(list(range(len(X))), n_to_sample)
    neighbor_indices = np.random.choice(list(range(1, k)), n_to_sample)

    X_base = X[base_indices]
    X_neighbor = X[ind[base_indices, neighbor_indices]]

    samples = X_base + np.multiply(np.random.rand(n_to_sample, 1),
                                   X_neighbor - X_base)

    # use 10 as label because 0 to 9 real classes and 1 fake/smoted = 10
    return samples, [cl] * n_to_sample

#major 로드 / 10240 - 총 4800개
Major_x,Major_y=load.ONE_sample_Read('D:/Data/signal_data/array/normalization/10240')

Major_x = Major_x[:4800]
Major_y = Major_y[:4800]

# minor 로드 / sample 갯수 10240 - (4850/3000), 5120 - (9700/6000), 2560 -(19400/12000)
S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y=load.ONE_mi_sample_Read('D:/Data/signal_data/csv/normalization/10240',1,96,96*2,10240,42) #97,3

Train_x, Train_y, Test_x, Test_y = Cnn.One_all_data_split(Major_x, Major_y, S_Minor_x, S_Minor_y, W_Minor_x, W_Minor_y, 7, 7,1)


# 각 major,minor train,test 비율, 시간(초)
# Train_x = np.concatenate((Major_x, S_Minor_x, W_Minor_x))
# Train_y = np.concatenate((Major_y, S_Minor_y, W_Minor_y))

'Generate --------------------------------------------------------------------------------------------------------------'
labels = [0,1,2,3,4,5,6]
label_num = []

generated_x = []
generated_y = []

for i in range(len(labels)):
    label = np.where(Train_y == labels[i])
    num = len(label[0])
    label_num.append(num)

for i in range(1, len(labels)):
    xclass, yclass = Get_minor_class(Train_x, Train_y, i)
    # xclass = xclass.detach().numpy()
    # xclass = xclass.numpy()

    # n = (label_num[0] - label_num[i])  # 생성된 샘플 데이터와 원본 데이터를 합산한 데이터의 개수를 원본 major 갯수에 동일하게 하기 위해서
    xsamp, ysamp = G_SM1(xclass, yclass, 5, 4700, i)
    ysamp = np.array(ysamp)

    generated_x.append(xsamp)
    generated_y.append(ysamp)

total_generated_x = np.vstack(generated_x)
total_generated_y = np.hstack(generated_y)

np.save('D:/Data/signal_data/array/generated/weak_imbalance/Standard_SMOTE/G_x.npy', total_generated_x)
np.save('D:/Data/signal_data/array/generated/weak_imbalance/Standard_SMOTE/G_y.npy', total_generated_y)

print('W_smote_finish')




















