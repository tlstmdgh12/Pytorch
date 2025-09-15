import copy
import scipy.io
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch import Tensor
from torch.utils.data import DataLoader,Dataset
from torch import optim
from torch.nn.modules.loss import CrossEntropyLoss
from pathlib import Path
import os
import load.Data_load as load
from torchsummary import summary
from sklearn.neighbors import NearestNeighbors
import model.structure.CNN as Cnn
from scipy.signal import savgol_filter
import time
from sklearn.manifold import TSNE
import tqdm

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

class Custom_data(Dataset):
    def __init__(self,x_q,x_k):
        self.x_len = x_q.shape[0]

        self.x_q = x_q.reshape(-1,1,1024,1)
        self.x_q = torch.FloatTensor(self.x_q)         # FloatTensor = 32비트의 부동 소수점 꼴의 텐서 자료형

        self.x_k = x_k.reshape(-1,1,1024,1)
        self.x_k = torch.FloatTensor(self.x_k)         # FloatTensor = 32비트의 부동 소수점 꼴의 텐서 자료형

    def __getitem__(self, index):
        x_ =  [self.x_q[index], self.x_k[index]]
        return x_

    def __len__(self):
        return self.x_len
class Test_custom_data(Dataset):
    def __init__(self,x,y):
        self.x = torch.FloatTensor(x)         # FloatTensor = 32비트의 부동 소수점 꼴의 텐서 자료형
        self.x = self.x.reshape(-1,1,1024,1)

        self.y = y
        self.len = self.y.shape[0]

    def __getitem__(self, index):

        return self.x[index], self.y[index]

    def __len__(self):
        return self.len

class Medium_Custom_data(Dataset):
    def __init__(self,x_q,x_k):
        self.x_len = x_q.shape[0]

        self.x_q = x_q.reshape(-1,1,5120,1)
        self.x_q = torch.FloatTensor(self.x_q)         # FloatTensor = 32비트의 부동 소수점 꼴의 텐서 자료형

        self.x_k = x_k.reshape(-1,1,5120,1)
        self.x_k = torch.FloatTensor(self.x_k)         # FloatTensor = 32비트의 부동 소수점 꼴의 텐서 자료형

    def __getitem__(self, index):
        x_ =  [self.x_q[index], self.x_k[index]]
        return x_

    def __len__(self):
        return self.x_len

class Medium_Test_custom_data(Dataset):
    def __init__(self,x,y):
        self.x = torch.FloatTensor(x)         # FloatTensor = 32비트의 부동 소수점 꼴의 텐서 자료형
        self.x = self.x.reshape(-1,1,5120,1)

        self.y = y
        self.len = self.y.shape[0]

    def __getitem__(self, index):

        return self.x[index], self.y[index]

    def __len__(self):
        return self.len

class Long_Custom_data(Dataset):
    def __init__(self,x_q,x_k):
        self.x_len = x_q.shape[0]

        self.x_q = x_q.reshape(-1,1,10240,1)
        self.x_q = torch.FloatTensor(self.x_q)         # FloatTensor = 32비트의 부동 소수점 꼴의 텐서 자료형

        self.x_k = x_k.reshape(-1,1,10240,1)
        self.x_k = torch.FloatTensor(self.x_k)         # FloatTensor = 32비트의 부동 소수점 꼴의 텐서 자료형

    def __getitem__(self, index):
        x_ =  [self.x_q[index], self.x_k[index]]
        # x_q,x_k = self.x_q[index], self.x_k[index]
        return x_

    def __len__(self):
        return self.x_len
class Long_Test_custom_data(Dataset):
    def __init__(self,x,y):
        self.x = torch.FloatTensor(x)         # FloatTensor = 32비트의 부동 소수점 꼴의 텐서 자료형
        self.x = self.x.reshape(-1,1,10240,1)

        self.y = y
        self.len = self.y.shape[0]

    def __getitem__(self, index):

        return self.x[index], self.y[index]

    def __len__(self):
        return self.len

'# MoCo architecture'
#1024
class Encoder(nn.Module):
    def __init__(self):
        super(Encoder, self).__init__()

        self.features = nn.Sequential(

            # size 1024->256
            nn.Conv2d(in_channels=1, out_channels=64, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            # nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2),
            # nn.Tanh(),
            # nn.ReLU(True),
            # nn.Dropout(0.3),
            nn.MaxPool2d(1, 2),

            # size 256->64
            nn.Conv2d(64,128,kernel_size=(4,1),stride=(2,1),padding=(1,0), bias=False),
            # nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2),
            # nn.Tanh(),
            # nn.ReLU(True),
            # nn.Dropout(0.3),
            nn.MaxPool2d(1, 2))



        # final layer is fully connected
        self.classifier = nn.Sequential(
            nn.Linear(64 * 128, 8 * 128),
            nn.ReLU(),

            nn.Linear(8 * 128, 100))


    def forward(self, x):
         x = self.features(x)
         x = x.view(-1, 64 * 128)
         x = self.classifier(x)

         return x

class Encoder_2(nn.Module):
    def __init__(self):
        super(Encoder_2, self).__init__()

        self.features = nn.Sequential(

            # size 1024->512
            nn.Conv2d(in_channels=1, out_channels=32, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            # nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            # nn.Tanh(),
            # nn.ReLU(True),
            # nn.Dropout(0.5),
            # nn.MaxPool2d(1, 2),

            # size 512->256
            nn.Conv2d(32, 64, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            # nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            # nn.Tanh(),
            # nn.ReLU(True),
            # nn.Dropout(0.5),
            # nn.MaxPool2d(1, 2),

            # size 256->128
            nn.Conv2d(64, 128, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            # nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            # nn.ReLU(True),
            # nn.Dropout(0.5),

            # size 128->64
            nn.Conv2d(128, 256, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            # nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True))
            # nn.Tanh(),
            # nn.ReLU(True))
            # nn.Dropout(0.5))
            # nn.MaxPool2d(1, 2))

            # size 64->32
            # nn.Conv2d(256, 512, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            # # nn.BatchNorm2d(256),
            # nn.LeakyReLU(0.2, inplace=True))
            # # nn.Tanh(),
            # # nn.ReLU(True))
            # # nn.Dropout(0.3)


        self.classifier = nn.Sequential(
            nn.Linear(256 * 64, 256 * 4),
            nn.ReLU(),

            nn.Linear(256 * 4, 100))

            # nn.Linear(256 * 64, 100))

    def forward(self, x):
        x = self.features(x)
        x = x.view(-1, 256 * 64)
        x = self.classifier(x)

        return x
class Encoder_3(nn.Module):
    def __init__(self):
        super(Encoder_3, self).__init__()

        self.features = nn.Sequential(

            # size 1024->512
            nn.Conv2d(in_channels=1, out_channels=32, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            # nn.BatchNorm2d(64),
            # nn.LeakyReLU(0.2, inplace=True),
            # nn.Tanh(),
            nn.ReLU(True),
            # nn.Dropout(0.5),
            # nn.MaxPool2d(1, 2),

            # size 512->256
            nn.Conv2d(32, 64, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            # nn.BatchNorm2d(64),
            # nn.LeakyReLU(0.2, inplace=True),
            # nn.Tanh(),
            nn.ReLU(True),
            # nn.Dropout(0.5),
            # nn.MaxPool2d(1, 2),

            # size 256->128
            nn.Conv2d(64, 128, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            # nn.BatchNorm2d(128),
            # nn.LeakyReLU(0.2, inplace=True))
            nn.ReLU(True))
            # nn.Dropout(0.5),



        self.classifier = nn.Sequential(
            nn.Linear(128 * 128, 128 * 8),
            nn.ReLU(),

            nn.Linear(128 * 8, 100))

            # nn.Linear(256 * 64, 100))

    def forward(self, x):
        x = self.features(x)
        x = x.view(-1, 128 * 128)
        x = self.classifier(x)

        return x
class Encoder_4(nn.Module):
    def __init__(self):
        super(Encoder_4, self).__init__()

        self.features = nn.Sequential(

            # size 1024->512
            nn.Conv2d(in_channels=1, out_channels=32, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            # nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            # nn.Tanh(),
            # nn.ReLU(True),
            # nn.Dropout(0.5),
            # nn.MaxPool2d(1, 2),

            # size 512->256
            nn.Conv2d(32, 64, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            # nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True))
            # nn.Tanh(),
            # nn.ReLU(True))
            # nn.Dropout(0.5),
            # nn.MaxPool2d(1, 2),



        self.classifier = nn.Sequential(
            nn.Linear(64 * 256, 8 * 256),
            # nn.ReLU(),
            nn.LeakyReLU(0.2),

            nn.Linear(8 * 256, 2 * 256),
            # nn.ReLU(),
            nn.LeakyReLU(0.2),

            nn.Linear(2 * 256, 100))

            # nn.Linear(256 * 64, 100))

    def forward(self, x):
        x = self.features(x)
        x = x.view(-1, 64 * 256)
        x = self.classifier(x)

        return x

#5120
class Medium_Encoder(nn.Module):
    def __init__(self):
        super(Medium_Encoder, self).__init__()
        # convolutional filters, work excellent with image data
        self.features = nn.Sequential(

            # size 5120->1280
            nn.Conv2d(1, 32, (4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            # nn.BatchNorm2d(32),
            # nn.LeakyReLU(0.2, inplace=True),
            nn.ReLU(),
            # nn.Dropout(0.5),
            nn.MaxPool2d(1, 2),

            #size 1280->320
            nn.Conv2d(32,64,(4,1),stride=(2,1),padding=(1,0), bias=False),
            # nn.BatchNorm2d(64),
            # nn.LeakyReLU(0.2, inplace=True),
            nn.ReLU(),
            # nn.Dropout(0.5),
            nn.MaxPool2d(1, 2),

            #size 320->80
            nn.Conv2d(64, 128, (4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            # nn.BatchNorm2d(128),
            # nn.LeakyReLU(0.2, inplace=True),
            nn.ReLU(),
            # nn.Dropout(0.5),
            nn.MaxPool2d(1, 2))

            # size 160 -> 40
            # nn.Conv2d(128, 256,(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            # # nn.BatchNorm2d(64),
            # nn.LeakyReLU(0.2, inplace=True),
            # # nn.ReLU(True),
            # # nn.Dropout(0.3),
            # nn.MaxPool2d(1, 2))

        # final layer is fully connected
        self.classifier = nn.Sequential(
            nn.Linear(80 * 128, 8 * 128),
            nn.ReLU(),

            nn.Linear(8 * 128, 100))

    def forward(self, x):
         x = self.features(x)
         x = x.view(-1, 80 * 128)
         x = self.classifier(x)

         return x
class Medium_Encoder_2(nn.Module):
    def __init__(self):
        super(Medium_Encoder_2, self).__init__()
        # convolutional filters, work excellent with image data
        self.features = nn.Sequential(

            # size 5120->1280
            nn.Conv2d(1, 32, (4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True),
            # nn.ReLU(True),
            # nn.Dropout(0.3),
            nn.MaxPool2d(1, 2),

            #size 1280->320
            nn.Conv2d(32,64,(4,1),stride=(2,1),padding=(1,0), bias=False),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            # nn.ReLU(True),
            # nn.Dropout(0.3),
            nn.MaxPool2d(1, 2),

            #size 320->80
            nn.Conv2d(64, 128, (4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            # nn.ReLU(True),
            # nn.Dropout(0.3),
            nn.MaxPool2d(1, 2),

            # size 80 -> 20
            nn.Conv2d(128, 256,(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            # nn.ReLU(True),
            # nn.Dropout(0.3),
            nn.MaxPool2d(1, 2))

        # final layer is fully connected
        self.classifier = nn.Sequential(
            nn.Linear(20 * 256, 5 * 256),
            nn.ReLU(),
            # nn.LeakyReLU(0.2, inplace=True),

            nn.Linear(5*256, 2* 256),
            nn.ReLU(),
            # nn.LeakyReLU(0.2, inplace=True),

            nn.Linear(2*256, 100))

    def forward(self, x):
         x = self.features(x)
         x = x.view(-1, 20 * 256)
         x = self.classifier(x)

         return x


#10240
class Long_Encoder(nn.Module):
    def __init__(self):
        super(Long_Encoder, self).__init__()

        self.features = nn.Sequential(

            # size 10240->2560
            nn.Conv2d(in_channels=1, out_channels=32, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            # nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            # nn.Tanh(),
            # nn.ReLU(True),
            # nn.Dropout(0.3),
            nn.MaxPool2d(1, 2),

            #size 2560->640
            nn.Conv2d(32,64,kernel_size=(4,1),stride=(2,1),padding=(1,0), bias=False),
            # nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            # nn.Tanh(),
            # nn.ReLU(True),
            # nn.Dropout(0.3),
            nn.MaxPool2d(1, 2),

            #size 640->160
            nn.Conv2d(64, 128, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            # nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            # nn.Tanh(),
            # nn.ReLU(True),
            # nn.Dropout(0.3),
            nn.MaxPool2d(1, 2),

            # size 160 -> (40,1)
            nn.Conv2d(128, 256, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            # nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            # nn.Tanh(),
            # nn.ReLU(True),
            # nn.Dropout(0.3),
            nn.MaxPool2d(1, 2))

        # final layer is fully connected
        self.classifier = nn.Sequential(
            nn.Linear(40 * 256, 4*256),
            # nn.ReLU(True),
            #
            nn.Linear(4*256, 100))

    def forward(self, x):
         x = self.features(x)
         x = x.view(-1, 40 * 256)
         x = self.classifier(x)

         return x

'# 분류기'
class Latent_lincls_6(nn.Module):
    def __init__(self):
        super(Latent_lincls_6, self).__init__()

        #trained enc에 lincls 붙여서 latent z를 classify
        self.lincls = nn.Sequential(
            nn.Linear(100,64),
            nn.ReLU(),
            # nn.LeakyReLU(0.2),

            nn.Linear(64,6))
            # nn.Linear(100,7))

    def forward(self, x):
         x = self.lincls(x)
         return x

class Latent_lincls_7(nn.Module):
    def __init__(self):
        super(Latent_lincls_7, self).__init__()

        #trained enc에 lincls 붙여서 latent z를 classify
        self.lincls = nn.Sequential(
            nn.Linear(100,64),
            # nn.ReLU(),
            # nn.LeakyReLU(0.2),

            nn.Linear(64,7))

            # nn.Linear(100,7))

    def forward(self, x):
         x = self.lincls(x)
         return x
class Latent_lincls_2_7(nn.Module):
    def __init__(self):
        super(Latent_lincls_2_7, self).__init__()

        #trained enc에 lincls 붙여서 latent z를 classify
        self.lincls = nn.Sequential(
            nn.Linear(64,7))

            # nn.Linear(100,7))

    def forward(self, x):
         x = self.lincls(x)
         return x

class Latent_lincls_14(nn.Module):
    def __init__(self):
        super(Latent_lincls_14, self).__init__()

        #trained enc에 lincls 붙여서 latent z를 classify
        self.lincls = nn.Sequential(
            nn.Linear(100,64),
            nn.ReLU(),
            # nn.LeakyReLU(0.2),

            nn.Linear(64,14))
            # nn.Linear(100,7))

    def forward(self, x):
         x = self.lincls(x)
         return x

#16 class 활용
class Latent_lincls_16(nn.Module):
    def __init__(self):
        super(Latent_lincls_16, self).__init__()

        #trained enc에 lincls 붙여서 latent z를 classify
        self.lincls = nn.Sequential(
            nn.Linear(100,64),
            nn.ReLU(),
            # nn.LeakyReLU(0.2),

            nn.Linear(64,16))
            # nn.Linear(100,7))

    def forward(self, x):
         x = self.lincls(x)
         return x


'# Mj를 포함 모든 데이터로 MoCo Train을 위한 sampling'
#class별 te의 balance를 Tr과 똑같이 imbalance하게
def Imbal_sampling(normal_path,de_path,x,y, imbal_ratio,split_ratio):

    N_x, N_y = load.ONE_sample_Read_2(normal_path, 'N_x', 'N_y')

    for i in range(len(x)):
        locals()[f'{x[i]}'], locals()[f'{y[i]}'] = load.ONE_sample_Read_2(de_path, f'{x[i]}', f'{y[i]}')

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

#Mi data 중 Tr에 활용하고 남은 것 전부 Te에 활용
def Imbal_sampling_2(normal_path,de_path,x,y, imbal_raio,split_ratio):

    N_x, N_y = load.ONE_sample_Read_2(normal_path, 'N_x', 'N_y')

    for i in range(len(x)):
        locals()[f'{x[i]}'], locals()[f'{y[i]}'] = load.ONE_sample_Read_2(de_path, f'{x[i]}', f'{y[i]}')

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
        locals()[f'te_mi_{x[i]}'], locals()[f'te_mi_{y[i]}'] = locals()[f'{x[i]}'][mi_tr_size:mi_tr_size+len(Te_N_x)] \
            , locals()[f'{y[i]}'][mi_tr_size:mi_tr_size+len(Te_N_x)]

        sum_te_mi_x.append(locals()[f'te_mi_{x[i]}']), sum_te_mi_y.append(locals()[f'te_mi_{y[i]}'])

    sum_te_mi_x = np.vstack(sum_te_mi_x)
    sum_te_mi_y = np.concatenate(sum_te_mi_y)

    Tr_x, Tr_y = np.concatenate([Tr_N_x, sum_tr_mi_x]), np.concatenate([Tr_N_y, sum_tr_mi_y])
    Te_x, Te_y = np.concatenate([Te_N_x, sum_te_mi_x]), np.concatenate([Te_N_y, sum_te_mi_y])

    return Tr_x, Tr_y ,Tr_x, Tr_y, Te_x, Te_y


'# Mi로만 MoCo Train을 위한 sampling'
#Testset class imbalance
def Imbal_sampling_mi(normal_path,de_path,x,y, imbal_ratio,split_ratio):

    N_x, N_y = load.ONE_sample_Read_2(normal_path, 'N_x', 'N_y')

    for i in range(len(x)):
        locals()[f'{x[i]}'], locals()[f'{y[i]}'] = load.ONE_sample_Read_2(de_path, f'{x[i]}', f'{y[i]}')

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

    return sum_tr_mi_x,sum_tr_mi_y,Tr_x, Tr_y, Te_x, Te_y

#Mi data 중 Tr에 활용하고 남은 것 전부 Te에 활용
def Imbal_sampling_2_mi(normal_path,de_path,x,y, imbal_ratio,split_ratio):

    N_x, N_y = load.ONE_sample_Read_2(normal_path, 'N_x', 'N_y')

    for i in range(len(x)):
        locals()[f'{x[i]}'], locals()[f'{y[i]}'] = load.ONE_sample_Read_2(de_path, f'{x[i]}', f'{y[i]}')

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
        locals()[f'te_mi_{x[i]}'], locals()[f'te_mi_{y[i]}'] = locals()[f'{x[i]}'][mi_tr_size:] \
            , locals()[f'{y[i]}'][mi_tr_size:]

        sum_te_mi_x.append(locals()[f'te_mi_{x[i]}']), sum_te_mi_y.append(locals()[f'te_mi_{y[i]}'])

    sum_te_mi_x = np.vstack(sum_te_mi_x)
    sum_te_mi_y = np.concatenate(sum_te_mi_y)

    Tr_x, Tr_y = np.concatenate([Tr_N_x, sum_tr_mi_x]), np.concatenate([Tr_N_y, sum_tr_mi_y])
    Te_x, Te_y = np.concatenate([Te_N_x, sum_te_mi_x]), np.concatenate([Te_N_y, sum_te_mi_y])

    return sum_tr_mi_x,sum_tr_mi_y,Tr_x, Tr_y, Te_x, Te_y

'# MoCo의 train을 위한 augmentation'
def Augmentation(raw_signal, std_ratio):

    '각 signal에서 2개씩 augmentation(query,key) '
    query = []
    key = []

    noise_signals = []
    smoothing_singals = []

    for sig_idx in range(len(raw_signal)):

        # 원본 데이터
        raw_sig = raw_signal[sig_idx]

        # 1-가우시안 노이즈 추가한 데이터
        std = std_ratio

        signal_len = len(raw_sig)
        signal_noise = np.zeros(signal_len, dtype=np.float)

        for i in range(signal_len):
            make_noise = np.random.randn()
            set_noise = std * make_noise

            signal_noise[i] = raw_sig[i] + set_noise

        # 2-원본에서 스무딩한 데이터
        signal_smoothing = savgol_filter(raw_sig, 5, 3)   # saval_filter(sig, windw_len, 다항식 차수)
                                                          # 다항식 차수란 스무딩 시 사용하는 다항 회귀모델의 차수를 의미
        # 1,2를 각각 append
        noise_signals.append(signal_noise)
        smoothing_singals.append(signal_smoothing)

    key = np.array(noise_signals)
    query = np.array(smoothing_singals)

    return query, key

'# Moco학습을 위한 함수'
def queue_data(data, k):
    return torch.cat([data, k], dim=0)
def dequeue_data(data, K):
    if len(data) > K:
        return data[-K:]
    else:
        return data
def initialize_queue(model_k, device, train_loader, K):
    queue = torch.zeros((0, 100), dtype=torch.float)        #queue_size = (0, latent_size)
    queue = queue.to(device)

    '#기존 버전'
    # # for data in (train_loader):
    #     x_k = data[1]
    #     x_k = x_k.to(device)
    #     k = model_k(x_k)
    #     k = k.detach()
    #     queue = queue_data(queue, k)
    #     queue = dequeue_data(queue, K)
    #

    '#수정 버전'
    for idx, data in enumerate(train_loader):
        if idx >= 1:
            x_k = data[1]
            x_k = x_k.to(device)
            k = model_k(x_k)
            k = k.detach()
            queue = queue_data(queue, k)
            queue = dequeue_data(queue, K)



    return queue
def momentum_update(model_q, model_k , beta=0.999):
    param_k = model_k.state_dict()
    param_q = model_q.named_parameters()
    for n, q in param_q:
        if n in param_k:
            param_k[n].data.copy_(beta * param_k[n].data + (1 - beta) * q.data)
    model_k.load_state_dict(param_k)

def show(test_set, targets, ret):
    target_ids = range(len(set(targets)))

    colors = ['r', 'g', 'b', 'c', 'm', 'y', 'k']

    plt.figure(figsize=(12, 10),dpi=200)

    ax = plt.subplot(aspect='equal')
    for label in set(targets):
        idx = np.where(np.array(targets) == label)[0]
        plt.scatter(ret[idx, 0], ret[idx, 1], c=colors[label], label=label, s=10,alpha = 0.7)
def latent_(te_x,te_y,model_q,model_path,model_,plt_dir,plt_):
    testset = Test_custom_data(te_x,te_y)

    # model_q = model.Encoder_v2().to(device)
    path = os.path.join(model_path,model_) # path = 모델 상위 폴더 + 하위 폴더 + 모델
    model_q.load_state_dict(torch.load(path, map_location=torch.device('cpu')))  # gpu에서 저장한 모델을 cpu에서 불러오기

    # tr_model = model.Encoder().to(device)

    data = []
    targets = []

    for m in tqdm.tqdm(testset):
        target = m[1]
        # target = target.int()
        targets.append(target)
        x = m[0]                                            # x_shape : (1,28,28)
        x = x.view(1, *x.shape)                             # enc의 input에 맞게 x reshape
        x = x.to(device)                                    # 저장된 모델에 올리기 위해서 tensor를 gpu에 올림
        latent = model_q(x)                                 # latent shape = (1,128)
        data.append(latent.detach().cpu().numpy()[0])       # latent.data -> latent.detach랑 같은 효과

    ret = TSNE(n_components=2, random_state=0).fit_transform(data)

    plt.ioff()

    show(testset, targets, ret)

    plt_path = os.path.join(plt_dir,plt_)

    plt.savefig(plt_path)
    plt.close()

'# moco train'
#signal len 1024
def MoCo_train(query, key, model_q, model_k,device,K, moco_batchsize,moco_lr, moco_epoch,model_path,moco_name,loss_,temp=0.07,):

    trainset = Custom_data(query, key)
    trainloader = DataLoader(trainset, batch_size=moco_batchsize, shuffle=True)

    optimizer = optim.Adam(model_q.parameters(), lr=moco_lr, weight_decay=0.0001)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50, eta_min=0)
    queue = initialize_queue(model_k, device, trainloader, K)

    for epoch in range(moco_epoch):
        train_start_time = time.time()

        model_q.train()
        total_loss = 0

        for data in trainloader:
            x_q = data[0]
            x_k = data[1]

            x_q, x_k = x_q.to(device), x_k.to(device)
            q = model_q(x_q)
            k = model_k(x_k)
            k = k.detach()

            N = data[0].shape[0]     # N = batch size
            K = queue.shape[0]       # K = dictionary size
            l_pos = torch.bmm(q.view(N, 1, -1), k.view(N, -1, 1))
            l_neg = torch.mm(q.view(N, -1), queue.T.view(-1, K))

            logits = torch.cat([l_pos.view(N, 1), l_neg], dim=1)

            labels = torch.zeros(N, dtype=torch.long)       #positive pair의 label(target)을 0으로 정의
            labels = labels.to(device)

            cross_entropy_loss = nn.CrossEntropyLoss()
            loss = cross_entropy_loss(logits / temp, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * x_q.size(0)

            momentum_update(model_q, model_k)

            queue = queue_data(queue, k)
            queue = dequeue_data(queue,K)

        scheduler.step()    #scheduler는 epoch마다 step!

        total_loss /= len(trainloader)

        print(f'MoCo Epoch : {epoch+1}  Loss : {total_loss:.3f}')

        if total_loss<= loss_:
            break

        train_end_time = time.time() - train_start_time
        # print('MoCo 1회 train에 소요된 시간 ... : {:.2f}'.format(train_end_time))

    torch.save(model_q.state_dict(), os.path.join(model_path, moco_name))

#signal len 5120
def Medidum_MoCo_train(query, key, model_q, model_k,device,K, moco_batchsize,moco_lr, moco_epoch,model_path,moco_name,loss_,temp=0.07,):

    trainset = Medium_Custom_data(query, key)
    trainloader = DataLoader(trainset, batch_size=moco_batchsize, shuffle=True)

    optimizer = optim.Adam(model_q.parameters(), lr=moco_lr, weight_decay=0.0001)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50, eta_min=0)
    queue = initialize_queue(model_k, device, trainloader, K)

    for epoch in range(moco_epoch):
        train_start_time = time.time()

        model_q.train()
        total_loss = 0

        for data in trainloader:
            x_q = data[0]
            x_k = data[1]

            x_q, x_k = x_q.to(device), x_k.to(device)
            q = model_q(x_q)
            k = model_k(x_k)
            k = k.detach()

            N = data[0].shape[0]     # N = batch size
            K = queue.shape[0]       # K = dictionary size
            l_pos = torch.bmm(q.view(N, 1, -1), k.view(N, -1, 1))
            l_neg = torch.mm(q.view(N, -1), queue.T.view(-1, K))

            logits = torch.cat([l_pos.view(N, 1), l_neg], dim=1)

            labels = torch.zeros(N, dtype=torch.long)       #positive pair의 label(target)을 0으로 정의
            labels = labels.to(device)

            cross_entropy_loss = nn.CrossEntropyLoss()
            loss = cross_entropy_loss(logits / temp, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * x_q.size(0)

            momentum_update(model_q, model_k)

            queue = queue_data(queue, k)
            queue = dequeue_data(queue,K)

        scheduler.step()    #scheduler는 epoch마다 step!

        total_loss /= len(trainloader)

        print(f'MoCo Epoch : {epoch+1}  Loss : {total_loss:.3f}')

        if total_loss<= loss_:
            break

        train_end_time = time.time() - train_start_time
        # print('MoCo 1회 train에 소요된 시간 ... : {:.2f}'.format(train_end_time))

    torch.save(model_q.state_dict(), os.path.join(model_path, moco_name))

#signal len 10240
def Long_MoCo_train(query, key, model_q, model_k,device,K, moco_batchsize,moco_lr, moco_epoch,model_path,moco_name,loss_,temp=0.07,):

    trainset = Long_Custom_data(query, key)
    trainloader = DataLoader(trainset, batch_size=moco_batchsize, shuffle=True)

    optimizer = optim.Adam(model_q.parameters(), lr=moco_lr, weight_decay=0.0001)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50, eta_min=0)
    queue = initialize_queue(model_k, device, trainloader, K)

    for epoch in range(moco_epoch):
        train_start_time = time.time()

        model_q.train()
        total_loss = 0

        for data in trainloader:
            x_q = data[0]
            x_k = data[1]

            x_q, x_k = x_q.to(device), x_k.to(device)
            q = model_q(x_q)
            k = model_k(x_k)
            k = k.detach()

            N = data[0].shape[0]     # N = batch size
            K = queue.shape[0]       # K = dictionary size
            l_pos = torch.bmm(q.view(N, 1, -1), k.view(N, -1, 1))
            l_neg = torch.mm(q.view(N, -1), queue.T.view(-1, K))

            logits = torch.cat([l_pos.view(N, 1), l_neg], dim=1)

            labels = torch.zeros(N, dtype=torch.long)       #positive pair의 label(target)을 0으로 정의
            labels = labels.to(device)

            cross_entropy_loss = nn.CrossEntropyLoss()
            loss = cross_entropy_loss(logits / temp, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * x_q.size(0)

            momentum_update(model_q, model_k)

            queue = queue_data(queue, k)
            queue = dequeue_data(queue,K)

        scheduler.step()    #scheduler는 epoch마다 step!

        total_loss /= len(trainloader)

        print(f'MoCo Epoch : {epoch+1}  Loss : {total_loss:.3f}')

        if total_loss<= loss_:
            break

        train_end_time = time.time() - train_start_time
        # print('MoCo 1회 train에 소요된 시간 ... : {:.2f}'.format(train_end_time))

    torch.save(model_q.state_dict(), os.path.join(model_path, moco_name))

'# Mi data oversampling'
def Get_minor_class(train_x,train_y,c):
    x_class = train_x[train_y == c]  #x_class -> c랑 label이 같은 데이터에서 x 데이터 추출
    y_class = train_y[train_y == c]  #y_class -> c랑 label이 같은 데이터에서 y 데이터 추출

    return x_class, y_class
    # return xclass, yclass
def G_SM1(X, y,k, n_to_sample, cl):

    # fitting the model
    nn = NearestNeighbors(n_neighbors=k, n_jobs=1)
    nn.fit(X) # x의 input으로 xclass 들어감
    dist, ind = nn.kneighbors(X)

    # generating samples
    base_indices = np.random.choice(list(range(len(X))), n_to_sample)
    neighbor_indices = np.random.choice(list(range(1, k)), n_to_sample)

    X_base = X[base_indices]
    X_neighbor = X[ind[base_indices, neighbor_indices]]

    samples = X_base + np.multiply(np.random.rand(n_to_sample, 1),X_neighbor - X_base)

    # use 10 as label because 0 to 9 real classes and 1 fake/smoted = 10
    return samples, [cl] * n_to_sample

def latent_Oversamp_6(enc,train_x,train_y,enc_type,generated_num,k):

    train_x = train_x.reshape(train_x.shape[0],1,-1,1)

    #모델 경로 설정
    model_path = 'C:\\Users\\com\\Desktop\\pytorch\\model\\save\\moco'
    enc_path = os.path.join(model_path, enc_type)

    #모델의 가중치만 가져오기
    enc.load_state_dict(torch.load(enc_path), strict=False)

    enc.eval()

    #각 클래스별 데이터 갯수 확인
    labels = [0,1,2,3,4,5]
    label_num = []

    #생성되는 x,y 저장0
    generated_x = []
    generated_y = []

    with torch.no_grad():
        for i in range(len(labels)):
            label = np.where(train_y == labels[i])
            num = len(label[0])
            label_num.append(num)

        '# range(1, len(labels)인 이유 -> 0번째는 mj이기 때문에 0번째 빼고 oversampling하기 위해서'
        for i in range(1,len(labels)):
            xclass, yclass = Get_minor_class(train_x,train_y,i)
            xclass = torch.Tensor(xclass)
            xclass = xclass.to(device)
            xclass = enc(xclass)
            xclass = xclass.detach().cpu().numpy()

            n = generated_num #생성할 데이터 갯수

            xsamp, ysamp = G_SM1(xclass, yclass, k, n, i)
            ysamp = np.array(ysamp)

            generated_x.append(xsamp)
            generated_y.append(ysamp)

    total_generated_x = np.vstack(generated_x)
    total_generated_y = np.hstack(generated_y)

    total_generated_x = total_generated_x.reshape(total_generated_x.shape[0], -1)

    return total_generated_x,total_generated_y
def latent_Oversamp_7(enc,train_x,train_y,enc_type,generated_num,k):

    train_x = train_x.reshape(train_x.shape[0],1,-1,1)

    #모델 경로 설정
    model_path = 'C:\\Users\\com\\Desktop\\pytorch\\model\\save\\moco'
    enc_path = os.path.join(model_path, enc_type)

    #모델의 가중치만 가져오기
    enc.load_state_dict(torch.load(enc_path), strict=False)

    enc.eval()

    #각 클래스별 데이터 갯수 확인
    labels = [0,1,2,3,4,5,6]
    label_num = []

    #생성되는 x,y 저장0
    generated_x = []
    generated_y = []

    with torch.no_grad():
        for i in range(len(labels)):
            label = np.where(train_y == labels[i])
            num = len(label[0])
            label_num.append(num)

        '# range(1, len(labels)인 이유 -> 0번째는 mj이기 때문에 0번째 빼고 oversampling하기 위해서'
        for i in range(1,len(labels)):
            xclass, yclass = Get_minor_class(train_x,train_y,i)
            xclass = torch.Tensor(xclass)
            xclass = xclass.to(device)
            xclass = enc(xclass)
            xclass = xclass.detach().cpu().numpy()

            n = generated_num #생성할 데이터 갯수

            xsamp, ysamp = G_SM1(xclass, yclass, k, n, i)
            ysamp = np.array(ysamp)

            generated_x.append(xsamp)
            generated_y.append(ysamp)

    total_generated_x = np.vstack(generated_x)
    total_generated_y = np.hstack(generated_y)

    total_generated_x = total_generated_x.reshape(total_generated_x.shape[0], -1)

    return total_generated_x,total_generated_y

def latent_Oversamp_14(enc,train_x,train_y,enc_type,generated_num,k):

    train_x = train_x.reshape(train_x.shape[0],1,-1,1)

    #모델 경로 설정
    model_path = 'C:\\Users\\com\\Desktop\\pytorch\\model\\save\\moco'
    enc_path = os.path.join(model_path, enc_type)

    #모델의 가중치만 가져오기
    enc.load_state_dict(torch.load(enc_path), strict=False)

    enc.eval()

    #각 클래스별 데이터 갯수 확인
    labels = [0,1,2,3,4,5,6,7,8,9,10,11,12,13]
    label_num = []

    #생성되는 x,y 저장0
    generated_x = []
    generated_y = []

    with torch.no_grad():
        for i in range(len(labels)):
            label = np.where(train_y == labels[i])
            num = len(label[0])
            label_num.append(num)

        '# range(1, len(labels)인 이유 -> 0번째는 mj이기 때문에 0번째 빼고 oversampling하기 위해서'
        for i in range(1,len(labels)):
            xclass, yclass = Get_minor_class(train_x,train_y,i)
            xclass = torch.Tensor(xclass)
            xclass = xclass.to(device)
            xclass = enc(xclass)
            xclass = xclass.detach().cpu().numpy()

            n = generated_num #생성할 데이터 갯수

            xsamp, ysamp = G_SM1(xclass, yclass, k, n, i)
            ysamp = np.array(ysamp)

            generated_x.append(xsamp)
            generated_y.append(ysamp)

    total_generated_x = np.vstack(generated_x)
    total_generated_y = np.hstack(generated_y)

    total_generated_x = total_generated_x.reshape(total_generated_x.shape[0], -1)

    return total_generated_x,total_generated_y
def latent_Oversamp_16(enc,train_x,train_y,enc_type,generated_num,k):

    train_x = train_x.reshape(train_x.shape[0],1,-1,1)

    #모델 경로 설정
    model_path = 'C:\\Users\\com\\Desktop\\pytorch\\model\\save\\moco'
    enc_path = os.path.join(model_path, enc_type)

    #모델의 가중치만 가져오기
    enc.load_state_dict(torch.load(enc_path), strict=False)

    enc.eval()

    #각 클래스별 데이터 갯수 확인
    labels = [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15]
    label_num = []

    #생성되는 x,y 저장0
    generated_x = []
    generated_y = []

    with torch.no_grad():
        for i in range(len(labels)):
            label = np.where(train_y == labels[i])
            num = len(label[0])
            label_num.append(num)

        '# range(1, len(labels)인 이유 -> 0번째는 mj이기 때문에 0번째 빼고 oversampling하기 위해서'
        for i in range(1,len(labels)):
            xclass, yclass = Get_minor_class(train_x,train_y,i)
            xclass = torch.Tensor(xclass)
            xclass = xclass.to(device)
            xclass = enc(xclass)
            xclass = xclass.detach().cpu().numpy()

            n = generated_num #생성할 데이터 갯수

            xsamp, ysamp = G_SM1(xclass, yclass, k, n, i)
            ysamp = np.array(ysamp)

            generated_x.append(xsamp)
            generated_y.append(ysamp)

    total_generated_x = np.vstack(generated_x)
    total_generated_y = np.hstack(generated_y)

    total_generated_x = total_generated_x.reshape(total_generated_x.shape[0], -1)

    return total_generated_x,total_generated_y

'Linscls(main task)를 위해서 원본 차원 데이터를 latent로 보내기'
def latent_tr(tr_x, enc, enc_type):
    # tr_x = np.concatenate([tr_x[0], tr_x[1], tr_x[2]])
    tr_x = tr_x.reshape(tr_x.shape[0], 1, -1, 1)

    model_path = 'C:\\Users\\com\\Desktop\\pytorch\\model\\save\\moco'
    enc_path = os.path.join(model_path, enc_type)

    # 모델의 가중치만 가져오기
    enc.load_state_dict(torch.load(enc_path), strict=False)
    enc.eval()

    total_tr_z =[]

    with torch.no_grad():
        x = torch.Tensor(tr_x)
        x = x.to(device)
        tr_z = enc(x)
        tr_z = tr_z.detach().cpu().numpy()
        total_tr_z.append(tr_z)

    total_tr_z = np.array(total_tr_z)
    total_tr_z = total_tr_z.reshape(-1,100)

    return total_tr_z
def latent_te(te_x, enc, enc_type):

    te_x = te_x.reshape(te_x.shape[0], 1, -1, 1)

    model_path = 'C:\\Users\\com\\Desktop\\pytorch\\model\\save\\moco'
    enc_path = os.path.join(model_path, enc_type)

    # 모델의 가중치만 가져오기
    enc.load_state_dict(torch.load(enc_path), strict=False)
    enc.eval()

    total_te_z = []

    with torch.no_grad():
        te_x = torch.Tensor(te_x)
        te_x = te_x.to(device)
        te_z = enc(te_x)
        te_z = te_z.detach().cpu().numpy()
        total_te_z.append(te_z)

    total_te_z = np.array(total_te_z)
    total_te_z = total_te_z.reshape(-1,100)

    return total_te_z




