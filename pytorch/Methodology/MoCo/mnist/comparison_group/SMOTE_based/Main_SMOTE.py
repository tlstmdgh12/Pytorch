import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset,DataLoader,random_split
from torchvision import datasets, transforms
import model.structure.CNN as Cnn
import load as Data_load
import load.Data_load as load
import pandas as pd
import numpy as np
import time
from sklearn.neighbors import NearestNeighbors
from matplotlib import pyplot as plt
from sklearn.metrics import accuracy_score, f1_score,precision_score, recall_score, confusion_matrix
torch.cuda.empty_cache() #gpu 캐시 데이터 삭제 - gpu out-of-memory 해결
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

class Lincls(nn.Module):
    def __init__(self):
        super(Lincls, self).__init__()

        self.lincls = nn.Sequential(
            nn.Linear(784, 256),
            nn.ReLU(),

            nn.Linear(256,64),
            nn.ReLU(),

            nn.Linear(64,10))

    def forward(self, x):
         x = self.lincls(x)
         return x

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

# Class_bal을 Class_imbal로 바꿈
def Class_imbal(raw_datasets,classes,mj_class,imbal_ratio):
    all_x = []

    #loader에서 데이터 빼오는 부분
    for batch_idx, (data, target) in enumerate(raw_datasets):

        x = data[0]
        all_x.append(x)

    # all_x = torch.cat(all_x,0)
    all_x = torch.tensor([tensor.numpy() for tensor in all_x])
    labels = raw_datasets.targets[:]

    # 빼온 데이터로 imbalance 상황 만드는 부분
    sum_mi_x = []
    sum_mi_labels = []

    for i in classes:
        # mj_sample_size = int(mj_num)

        if i == mj_class :
            mj_sample_size = int(len(all_x[labels == i]))

            mj_x = all_x[labels == i][:mj_sample_size]
            mj_labels = labels[labels== i][:mj_sample_size]

        else :
            len_data = len(all_x[labels == i])
            mi_sample_size = int(len_data * imbal_ratio)

            np.random.choice(42)
            shuffle = np.random.choice(len_data,mi_sample_size,replace=False)

            mi_x = all_x[labels== i][shuffle]
            mi_labels = labels[labels== i][shuffle]

            sum_mi_x.append(mi_x)
            sum_mi_labels.append(mi_labels)

    sum_mi_x = torch.cat(sum_mi_x, dim=0)
    sum_mi_labels = torch.cat(sum_mi_labels, dim=0)

    imbal_x = torch.cat([mj_x, sum_mi_x], dim=0)
    imbal_label = torch.cat([mj_labels, sum_mi_labels], dim=0)

    print('Samling Done')

    return imbal_x, imbal_label

# smote로 data 생성
def Generate_data(Tr_x,Tr_y,Generate_num,classes):
    G_x, G_y = [], []


    for i in range(1, len(classes)):
        xclass, yclass = Get_minor_class(Tr_x, Tr_y, i)
        xsamp, ysamp = G_SM1(xclass, yclass, 5, Generate_num, i)
        ysamp = np.array(ysamp)

        G_x.append(xsamp)
        G_y.append(ysamp)

    All_G_x = np.vstack(G_x)
    All_G_y = np.hstack(G_y)

    return All_G_x,All_G_y