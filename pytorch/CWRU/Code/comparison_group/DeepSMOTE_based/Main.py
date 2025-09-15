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
from torch.utils.data import TensorDataset, DataLoader,Dataset
from torch import optim
from torch.nn.modules.loss import CrossEntropyLoss
from pathlib import Path
from CWRU.helper import get_df_all, download
from CWRU.train_helper import get_dataloader, fit, validate
import CWRU.nn_model
from CWRU.data_urls import URLS
import os
import load.Data_load as load
from torchsummary import summary
from sklearn.neighbors import NearestNeighbors
import model.structure.CNN as Cnn
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

'#signal len 1024'
class Encoder(nn.Module):
    def __init__(self):
        super(Encoder, self).__init__()

        self.features = nn.Sequential(

            # size 1024->256
            nn.Conv2d(in_channels=1, out_channels=32, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            # nn.BatchNorm2d(32),
            # nn.LeakyReLU(0.2),
            # nn.Tanh(),
            nn.ReLU(True),
            # nn.Dropout(0.3),
            nn.MaxPool2d(1, 2),

            # size 256->64
            nn.Conv2d(32,64,kernel_size=(4,1),stride=(2,1),padding=(1,0), bias=False),
            nn.BatchNorm2d(64),
            # nn.LeakyReLU(0.2),
            # nn.Tanh(),
            nn.ReLU(True),
            # nn.Dropout(0.3),
            nn.MaxPool2d(1, 2))

            #size 64->16
            # nn.Conv2d(128, 256, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            # nn.BatchNorm2d(256),
            # nn.LeakyReLU(0.2, inplace=True),
            # # nn.Tanh(),
            # # nn.ReLU(True),
            # # nn.Dropout(0.3),
            # nn.MaxPool2d(1, 2))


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
class Decoder(nn.Module):
    def __init__(self):
        super(Decoder, self).__init__()

        self.fc = nn.Sequential(
            nn.Linear(100, 8 * 128),
            nn.ReLU(),

            nn.Linear(8 * 128,128 * 64 * 1))

        # deconvolutional filters, essentially inverse of convolutional filters
        self.deconv = nn.Sequential(

            #size 64->256
            nn.ConvTranspose2d(in_channels=128, out_channels=64, kernel_size=(8, 1), stride=(4, 1), padding=(2, 0), bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            # nn.LeakyReLU(0.2, inplace=True),
            # nn.Dropout(0.3),

            #size 256->1024
            nn.ConvTranspose2d(64, 1, kernel_size=(8, 1), stride=(4, 1), padding=(2, 0), bias=False),
            # nn.BatchNorm2d(128),
            nn.Tanh())


    def forward(self, x):
        # print('dec')
        # print('input ',x.size())
        x = self.fc(x)
        x = x.view(-1, 128, 64, 1)
        x = self.deconv(x)
        return x

class Encoder_2(nn.Module):
    def __init__(self):
        super(Encoder_2, self).__init__()

        self.features = nn.Sequential(

            # size 1024->256
            nn.Conv2d(in_channels=1, out_channels=64, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            # nn.BatchNorm2d(64),
            # nn.LeakyReLU(0.2, inplace=True),
            # nn.Tanh(),
            nn.ReLU(True),
            # nn.Dropout(0.3),
            nn.MaxPool2d(1, 2),

            # size 256->64
            nn.Conv2d(64, 128, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            # nn.BatchNorm2d(128),
            # nn.LeakyReLU(0.2, inplace=True),
            # nn.Tanh(),
            nn.ReLU(True),
            # nn.Dropout(0.3),
            nn.MaxPool2d(1, 2),

            # size 64->16
            nn.Conv2d(128, 256, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            # nn.BatchNorm2d(256),
            # nn.LeakyReLU(0.2, inplace=True),
            # nn.Tanh(),
            nn.ReLU(True),
            # nn.Dropout(0.3),
            nn.MaxPool2d(1, 2))

        # final layer is fully connected
        self.classifier = nn.Sequential(
            nn.Linear(16 * 256, 4 * 256),
            nn.ReLU(True),

            nn.Linear(4 * 256, 100))

    def forward(self, x):
        x = self.features(x)
        x = x.view(-1, 16 * 256)
        x = self.classifier(x)

        return x
class Decoder_2(nn.Module):
    def __init__(self):
        super(Decoder_2, self).__init__()

        self.fc = nn.Sequential(
            nn.Linear(100, 4 * 256),
            nn.ReLU(True),

            nn.Linear(4 * 256, 16 * 256))

        # deconvolutional filters, essentially inverse of convolutional filters
        self.deconv = nn.Sequential(

            # size 16->64
            nn.ConvTranspose2d(in_channels=256, out_channels=128, kernel_size=(8, 1), stride=(4, 1), padding=(2, 0),bias=False),
            # nn.BatchNorm2d(64),
            nn.ReLU(True),
            # nn.Dropout(0.3),

            # size 64->256
            nn.ConvTranspose2d(in_channels=128, out_channels=64, kernel_size=(8, 1), stride=(4, 1), padding=(2, 0),bias=False),
            # nn.BatchNorm2d(64),
            nn.ReLU(True),
            # nn.LeakyReLU(0.2, inplace=True),
            # nn.Dropout(0.3),

            # size 256->1024
            nn.ConvTranspose2d(64, 1, kernel_size=(8, 1), stride=(4, 1), padding=(2, 0), bias=False),
            # nn.BatchNorm2d(128),
            nn.Tanh())

    def forward(self, x):
        # print('dec')
        # print('input ',x.size())
        x = self.fc(x)
        x = x.view(-1, 256, 16, 1)
        x = self.deconv(x)
        return x

class Encoder_3(nn.Module):
    def __init__(self):
        super(Encoder_3, self).__init__()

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

class Decoder_3(nn.Module):
    def __init__(self):
        super(Decoder_3, self).__init__()

        self.fc = nn.Sequential(
            nn.Linear(100, 4 * 256),
            nn.ReLU(),

            nn.Linear(4 * 256, 256 * 64))

        # deconvolutional filters, essentially inverse of convolutional filters
        self.deconv = nn.Sequential(

            #size 64->128
            nn.ConvTranspose2d(in_channels=256, out_channels=128, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            # nn.BatchNorm2d(64),
            nn.ReLU(),
            # nn.LeakyReLU(0.2, inplace=True),
            # nn.Dropout(0.3),

            # size 128->256
            nn.ConvTranspose2d(in_channels=128, out_channels=64, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0),bias=False),
            # nn.BatchNorm2d(64),
            nn.ReLU(),
            # nn.LeakyReLU(0.2, inplace=True),
            # nn.Dropout(0.3),

            # size 256->512
            nn.ConvTranspose2d(in_channels=64, out_channels=32, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0),bias=False),
            # nn.BatchNorm2d(64),
            nn.ReLU(),
            # nn.LeakyReLU(0.2, inplace=True),
            # nn.Dropout(0.3),

            #size 512->1024
            nn.ConvTranspose2d(32, 1, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            # nn.BatchNorm2d(128),
            nn.Tanh())


    def forward(self, x):
        # print('dec')
        # print('input ',x.size())
        x = self.fc(x)
        x = x.view(-1, 256, 64, 1)
        x = self.deconv(x)
        return x

# Enc = Encoder_3().to(device)
# Dec = Decoder_3().to(device)
#
#
# summary(Enc, (1,1024,1))
#
# summary(ex, (256,100))

'#signal len 10240'
class Long_Encoder(nn.Module):
    def __init__(self):
        super(Long_Encoder, self).__init__()

        self.features = nn.Sequential(

            # size 10240->2560
            nn.Conv2d(in_channels=1, out_channels=32, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            # nn.BatchNorm2d(32),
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

            # size 160 -> 40
            nn.Conv2d(128, 256, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            # nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            # nn.Tanh(),
            # nn.ReLU(True),
            # nn.Dropout(0.3),
            nn.MaxPool2d(1, 2))

        # final layer is fully connected
        self.classifier = nn.Sequential(
            nn.Linear(40 * 256, 4 * 256),
            nn.ReLU(True),
            #
            nn.Linear(4 * 256, 100))

    def forward(self, x):
         x = self.features(x)
         x = x.view(-1, 40 * 256)
         x = self.classifier(x)

         return x
class Long_Decoder(nn.Module):
    def __init__(self):
        super(Long_Decoder, self).__init__()

        self.fc = nn.Sequential(
            nn.Linear(100, 4 * 256),
            nn.ReLU(True),

            nn.Linear(4 * 256, 256 * 40 * 1))
            # nn.ReLU())

        # deconvolutional filters, essentially inverse of convolutional filters
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(in_channels=256, out_channels=128, kernel_size=(8, 1), stride=(4, 1), padding=(2, 0), bias=False),
            # nn.BatchNorm2d(128),
            nn.ReLU(True),
            # nn.LeakyReLU(0.2, inplace=True),
            # nn.Dropout(0.3),

            nn.ConvTranspose2d(128, 64, kernel_size=(8, 1), stride=(4, 1), padding=(2, 0), bias=False),
            # nn.BatchNorm2d(64),
            nn.ReLU(True),
            # nn.LeakyReLU(0.2, inplace=True),
            # nn.Dropout(0.3),

            nn.ConvTranspose2d(64, 32, kernel_size=(8, 1), stride=(4, 1), padding=(2, 0), bias=False),
            # nn.BatchNorm2d(32),
            nn.ReLU(True),
            # nn.LeakyReLU(0.2, inplace=True),
            # nn.Dropout(0.3),

            nn.ConvTranspose2d(32, 1, kernel_size=(8, 1), stride=(4, 1), padding=(2, 0), bias=False),
            # nn.Sigmoid())
            nn.Tanh())

    def forward(self, x):
        # print('dec')
        # print('input ',x.size())
        x = self.fc(x)
        x = x.view(-1, 256, 40, 1)
        x = self.deconv(x)
        return x


class Custom_data(Dataset):
    def __init__(self,x_data, y_data):
        self.x_data = x_data.reshape(-1,1,1024,1)
        self.x_data = torch.FloatTensor(self.x_data)    # FloatTensor = 32비트의 부동 소수점 꼴의 텐서 자료형
        # self.x_data = self.x_data
        self.y_data = torch.LongTensor(y_data)          # LongTensor = 64비트의 부호 있는 정수 꼴의 텐서 자료형
        self.len = self.y_data.shape[0]

    def __getitem__(self, index):                       # __getitem__ : 인스턴스 인덱스 접근 method
        return self.x_data[index],self.y_data[index]

    def __len__(self):                                  # __len__(self) : 인스턴스의 리스트 길이를 반환하는 함수
        return self.len
class Custom_data_2(Dataset):
    def __init__(self,x_data, y_data):
        self.x_data = x_data.reshape(-1,1,10240,1)
        self.x_data = torch.FloatTensor(self.x_data)    # FloatTensor = 32비트의 부동 소수점 꼴의 텐서 자료형
        # self.x_data = self.x_data
        self.y_data = torch.LongTensor(y_data)          # LongTensor = 64비트의 부호 있는 정수 꼴의 텐서 자료형
        self.len = self.y_data.shape[0]

    def __getitem__(self, index):                       # __getitem__ : 인스턴스 인덱스 접근 method
        return self.x_data[index],self.y_data[index]

    def __len__(self):                                  # __len__(self) : 인스턴스의 리스트 길이를 반환하는 함수
        return self.len

class Custom_data_3(Dataset):
    def __init__(self,x_data, y_data):
        self.x_data = x_data.reshape(-1,1,5120,1)
        self.x_data = torch.FloatTensor(self.x_data)    # FloatTensor = 32비트의 부동 소수점 꼴의 텐서 자료형
        # self.x_data = self.x_data
        self.y_data = torch.LongTensor(y_data)          # LongTensor = 64비트의 부호 있는 정수 꼴의 텐서 자료형
        self.len = self.y_data.shape[0]

    def __getitem__(self, index):                       # __getitem__ : 인스턴스 인덱스 접근 method
        return self.x_data[index],self.y_data[index]

    def __len__(self):                                  # __len__(self) : 인스턴스의 리스트 길이를 반환하는 함수
        return self.len

#signal len 1024 , 6 class 활용
class Lincls(nn.Module):
    def __init__(self):
        super(Lincls,self).__init__()
        self.features = nn.Sequential(

            # size 1024 -> 256
            nn.Conv2d(1, 64, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            nn.ReLU(),
            nn.MaxPool2d(1, 2),

            # size 256 -> 64
            nn.Conv2d(64,128,(4,1),stride=(2,1),padding=(1,0), bias=False),
            nn.ReLU(),
            nn.MaxPool2d(1,2))


        self.classifier = nn.Sequential(

            nn.Linear(64*128,128),
            nn.ReLU(),

            nn.Linear(128,6))

    def forward(self,x):
        x=self.features(x)
        x=x.view(-1, 64 * 128)
        x=self.classifier(x)

        return x

#signal len 1024 , 7 class 활용
class Lincls_7(nn.Module):
    def __init__(self):
        super(Lincls_7,self).__init__()
        self.features = nn.Sequential(

            # size 1024 -> 256
            nn.Conv2d(1, 64, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            nn.ReLU(),
            nn.MaxPool2d(1, 2),

            # size 256 -> 64
            nn.Conv2d(64,128,(4,1),stride=(2,1),padding=(1,0), bias=False),
            nn.ReLU(),
            nn.MaxPool2d(1,2))


        self.classifier = nn.Sequential(

            nn.Linear(64*128,128),
            nn.ReLU(),

            nn.Linear(128,7))

    def forward(self,x):
        x=self.features(x)
        x=x.view(-1, 64 * 128)
        x=self.classifier(x)

        return x

#signal len 1024 , 14 class 활용
class Lincls_14(nn.Module):
    def __init__(self):
        super(Lincls_14,self).__init__()
        self.features = nn.Sequential(

            # size 1024 -> 256
            nn.Conv2d(1, 64, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            nn.ReLU(),
            nn.MaxPool2d(1, 2),

            # size 256 -> 64
            nn.Conv2d(64,128,(4,1),stride=(2,1),padding=(1,0), bias=False),
            nn.ReLU(),
            nn.MaxPool2d(1,2))


        self.classifier = nn.Sequential(

            nn.Linear(64*128,128),
            nn.ReLU(),

            nn.Linear(128,14))

    def forward(self,x):
        x=self.features(x)
        x=x.view(-1, 64 * 128)
        x=self.classifier(x)

        return x

#signal len 1024 , 16 class 활용
class Lincls_16(nn.Module):
    def __init__(self):
        super(Lincls_16,self).__init__()
        self.features = nn.Sequential(

            # size 1024 -> 256
            nn.Conv2d(1, 64, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            nn.ReLU(),
            nn.MaxPool2d(1, 2),

            # size 256 -> 64
            nn.Conv2d(64,128,(4,1),stride=(2,1),padding=(1,0), bias=False),
            nn.ReLU(),
            nn.MaxPool2d(1,2))


        self.classifier = nn.Sequential(

            nn.Linear(64*128,128),
            nn.ReLU(),

            nn.Linear(128,16))

    def forward(self,x):
        x=self.features(x)
        x=x.view(-1, 64 * 128)
        x=self.classifier(x)

        return x

#signal len 5120, 7 class 활용
class Medium_Lincls_7(nn.Module):
    def __init__(self):
        super(Medium_Lincls_7, self).__init__()
        self.features = nn.Sequential(

            # size 5120 -> 1280
            nn.Conv2d(1, 64, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            nn.ReLU(),
            nn.MaxPool2d(1, 2),

            # size 1280 -> 320
            nn.Conv2d(64, 128, (4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            nn.ReLU(),
            nn.MaxPool2d(1, 2),

            # size 320 -> 80
            nn.Conv2d(128, 256, (4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            nn.ReLU(),
            nn.MaxPool2d(1, 2))

        self.classifier = nn.Sequential(
            # nn.Dropout(0.5),

            nn.Linear(80 * 256, 8 * 256),
            nn.ReLU(),
            # nn.Dropout(0.5),

            nn.Linear(8 * 256, 256),
            nn.ReLU(),

            nn.Linear(256, 7))

    def forward(self, x):
        x = self.features(x)
        x = x.view(-1, 80 * 256)
        x = self.classifier(x)

        return x

class Medium_Lincls_2_7(nn.Module):
    def __init__(self):
        super(Medium_Lincls_2_7, self).__init__()
        self.features = nn.Sequential(

            # size 5120 -> 1280
            nn.Conv2d(1, 64, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            nn.ReLU(),
            nn.MaxPool2d(1, 2),

            # size 1280 -> 320
            nn.Conv2d(64, 128, (4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            nn.ReLU(),
            nn.MaxPool2d(1, 2),

            # size 320 -> 80
            nn.Conv2d(128, 256, (4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            nn.ReLU(),
            nn.MaxPool2d(1, 2),

            # size 80 -> 20
            nn.Conv2d(256, 512, (4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            nn.ReLU(),
            nn.MaxPool2d(1, 2))


        self.classifier = nn.Sequential(
            # nn.Dropout(0.5),

            nn.Linear(20 * 512, 8 * 256),
            nn.ReLU(),
            # nn.Dropout(0.5),

            nn.Linear(8 * 256, 256),
            nn.ReLU(),

            nn.Linear(256, 7))

    def forward(self, x):
        x = self.features(x)
        x = x.view(-1, 20 * 512)
        x = self.classifier(x)

        return x

#signal len 10240 , 6 class 활용
class Long_Lincls(nn.Module):
    def __init__(self):
        super(Long_Lincls,self).__init__()
        self.features = nn.Sequential(

            #size 10240 -> 2560
            nn.Conv2d(1, 64, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            nn.ReLU(),
            nn.MaxPool2d(1, 2),

            # size 2560 -> 640
            nn.Conv2d(64,128,(4,1),stride=(2,1),padding=(1,0), bias=False),
            nn.ReLU(),
            nn.MaxPool2d(1,2),

            # size 640 -> 160
            nn.Conv2d(128, 256, (4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            nn.ReLU(),
            nn.MaxPool2d(1, 2),

            # size 160 -> 40
            nn.Conv2d(256, 512,(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            nn.ReLU(),
            nn.MaxPool2d(1, 2))

        self.classifier = nn.Sequential(
            # nn.Dropout(0.5),

            nn.Linear(40*512,512),
            nn.ReLU(),
            # nn.Dropout(0.5),

            nn.Linear(512,128),
            nn.ReLU(),

            nn.Linear(128,6))

    def forward(self,x):
        x=self.features(x)
        x=x.view(-1,40*512)
        x=self.classifier(x)

        return x

class Long_Lincls_7(nn.Module):
    def __init__(self):
        super(Long_Lincls_7,self).__init__()
        self.features = nn.Sequential(


            nn.Conv2d(1, 64, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            nn.ReLU(),
            nn.MaxPool2d(1, 2),

            nn.Conv2d(64,128,(4,1),stride=(2,1),padding=(1,0), bias=False),
            nn.ReLU(),
            nn.MaxPool2d(1,2),

            nn.Conv2d(128, 256, (4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            nn.ReLU(),
            nn.MaxPool2d(1, 2),

            nn.Conv2d(256, 512,(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            nn.ReLU(),
            nn.MaxPool2d(1, 2))

        self.classifier = nn.Sequential(
            # nn.Dropout(0.5),

            nn.Linear(40*512,2*512),
            nn.ReLU(),
            # nn.Dropout(0.5),

            nn.Linear(2*512,128),
            nn.ReLU(),

            nn.Linear(128,7))

    def forward(self,x):
        x=self.features(x)
        x=x.view(-1,40*512)
        x=self.classifier(x)

        return x

#signal len 10240 , 16 class 활용
class Long_Lincls_16(nn.Module):
    def __init__(self):
        super(Long_Lincls_16,self).__init__()
        self.features = nn.Sequential(

            nn.Conv2d(1, 64, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            nn.ReLU(),
            nn.MaxPool2d(1, 2),

            nn.Conv2d(64,128,(4,1),stride=(2,1),padding=(1,0), bias=False),
            nn.ReLU(),
            nn.MaxPool2d(1,2),

            nn.Conv2d(128, 256, (4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            nn.ReLU(),
            nn.MaxPool2d(1, 2),

            nn.Conv2d(256, 512,(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            nn.ReLU(),
            nn.MaxPool2d(1, 2))

        self.classifier = nn.Sequential(
            # nn.Dropout(0.5),

            nn.Linear(40*512,512),
            nn.ReLU(),
            # nn.Dropout(0.5),

            nn.Linear(512,128),
            nn.ReLU(),

            nn.Linear(128,16))

    def forward(self,x):
        x=self.features(x)
        x=x.view(-1,40*512)
        x=self.classifier(x)

        return x

class Long_Lincls_14(nn.Module):
    def __init__(self):
        super(Long_Lincls_14,self).__init__()
        self.features = nn.Sequential(

            nn.Conv2d(1, 64, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            nn.ReLU(),
            nn.MaxPool2d(1, 2),

            nn.Conv2d(64,128,(4,1),stride=(2,1),padding=(1,0), bias=False),
            nn.ReLU(),
            nn.MaxPool2d(1,2),

            nn.Conv2d(128, 256, (4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            nn.ReLU(),
            nn.MaxPool2d(1, 2),

            nn.Conv2d(256, 512,(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            nn.ReLU(),
            nn.MaxPool2d(1, 2))

        self.classifier = nn.Sequential(
            # nn.Dropout(0.5),

            nn.Linear(40*512,512),
            # nn.ReLU(),
            # nn.Dropout(0.5),

            nn.Linear(512,14))
            # nn.ReLU(),

            # nn.Linear(128,14))

    def forward(self,x):
        x=self.features(x)
        x=x.view(-1,40*512)
        x=self.classifier(x)

        return x

#Te imbalance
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

#Te balance 맞춤
def Imbal_sampling_2(normal_path,de_path,x,y, imbal_ratio,split_ratio):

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

    return Tr_x, Tr_y, Te_x, Te_y


def Deep_train(encoder,decoder,learing_rate,epochs,batch_size,train_x,train_y,train_loader):

    criterion = nn.MSELoss()
    criterion = criterion.to(device)

    enc_optim = torch.optim.Adam(encoder.parameters(), lr=learing_rate)
    dec_optim = torch.optim.Adam(decoder.parameters(), lr=learing_rate)

    # enc_optim = torch.optim.Adam(encoder.parameters(), lr=learing_rate, betas=(0.5, 0.999))
    # dec_optim = torch.optim.Adam(decoder.parameters(), lr=learing_rate, betas=(0.5, 0.999))

    for epoch in range(epochs):
        sum_loss = 0.0
        mse_loss = 0.0
        mse2_loss = 0.0

        encoder.train()
        decoder.train()

        for x, y in train_loader:
            encoder.zero_grad()                 # zero_grad() : backpro 하기전에 gradients를 다시 zero로 setting
            decoder.zero_grad()
            x, y = x.to(device), y.to(device)   # x_shape = (batch,1,signal_len,1)
            y_numpy = y.detach().cpu().numpy()

            '#1 Recon.Loss ---------------------------------------------------------------------------------------------'

            z = encoder(x)
            x_hat = decoder(z)

            mse = criterion(x_hat,x)

            '#2 Shuffle Recon.Loss -------------------------------------------------------------------------------------'

            # 2-1 (정상과 이상 모두 포함)까지의 label 중 한개 랜덤 선택
            random_label = np.random.choice(6, 1)
            x_choice = train_x[train_y == int(random_label)]
            y_choice = train_y[train_y == int(random_label)]

            # 2-2
            x_chocie_len = len(x_choice)
            sample_size = min(x_chocie_len, batch_size)
            shuffle = np.random.choice(list(range(len(x_choice))), sample_size, replace=False).astype(int) # replace=False -> 비복원추출

            x_sample = x_choice[shuffle] # x_chocie 최대 batch_size까지만 순서 섞어서 추출
            y_sample = y_choice[shuffle] # y_chocie 최대 batch_size까지만 순서 섞어서 추출

            x_sample_len = len(x_sample)

            x_sample_minus = np.arange(1, x_sample_len)
            change_order = np.append(x_sample_minus, 0)

            # x_sample_new -> x_sample에서 순서를 한 개씩 민 거, loss 계산용으로 encoder에 들어가기 전에 따로 만들어 둔 것
            x_sample_new = (x_sample[[change_order], :])
            x_sample_new = x_sample_new.reshape(x_sample_new.shape[1], x_sample_new.shape[0], x_sample_new.shape[2],1)

            x_sample_new = torch.Tensor(x_sample_new)
            x_sample_new = x_sample_new.to(device)

            # encode xclass to feature space
            x_sample = torch.Tensor(x_sample)
            x_sample = x_sample.to(device)
            x_sample = x_sample.reshape(x_sample.shape[0], 1, x_sample.shape[1],1)
            x_sample = encoder(x_sample)
            # print('xclass ',xclass.shape)

            x_sample = x_sample.detach().cpu().numpy()    # detach = torch에서는 tensor 연산을 모두 기록하고 하는데 연산 기록으로부터 분리한 tensor을 반환하는 method

            z_sample_new = (x_sample[[change_order], :])  # x_sample을 encoder 후 z를 순서 바꿈
            z_sample_new = np.squeeze(z_sample_new)

            z_sample_new = torch.Tensor(z_sample_new)
            z_sample_new = z_sample_new.to(device)

            x_sample_hat = decoder(z_sample_new)

            mse2 = criterion(x_sample_hat, x_sample_new) # 순서

            comb_loss = mse2 + mse
            comb_loss.backward()

            enc_optim.step()
            dec_optim.step()

            sum_loss += comb_loss.item() * x.size(0)
            mse_loss += mse.item() * x.size(0)
            mse2_loss += mse2.item() * x.size(0)

        sum_loss = sum_loss / len(train_loader)
        mse_loss = mse_loss / len(train_loader)
        mse2_loss = mse2_loss / len(train_loader)

        if epoch % 5 == 0:
            print('Epoch: {} \tSum Loss: {:.3f} \tmse loss: {:.3f} \tmse2 loss: {:.3f}'.format(epoch, sum_loss, mse_loss,mse2_loss))

    # model 저장
    torch.save(encoder.state_dict(), f'C:/Users/com/Desktop/pytorch/model/save/weak_imbalance/DeepSMOTE/signal/encoder/bal_enc.pth')
    torch.save(decoder.state_dict(), f'C:/Users/com/Desktop/pytorch/model/save/weak_imbalance/DeepSMOTE/signal/decoder/bal_dec.pth')

    # return x,x_hat,x_sample_new,x_sample_hat

# class 16개 사용
def Deep_train_16(encoder,decoder,learing_rate,epochs,batch_size,train_x,train_y,train_loader):

    criterion = nn.MSELoss()
    criterion = criterion.to(device)

    enc_optim = torch.optim.Adam(encoder.parameters(), lr=learing_rate)
    dec_optim = torch.optim.Adam(decoder.parameters(), lr=learing_rate)

    # enc_optim = torch.optim.Adam(encoder.parameters(), lr=learing_rate, betas=(0.5, 0.999))
    # dec_optim = torch.optim.Adam(decoder.parameters(), lr=learing_rate, betas=(0.5, 0.999))

    for epoch in range(epochs):
        sum_loss = 0.0
        mse_loss = 0.0
        mse2_loss = 0.0

        encoder.train()
        decoder.train()

        for x, y in train_loader:
            encoder.zero_grad()                 # zero_grad() : backpro 하기전에 gradients를 다시 zero로 setting
            decoder.zero_grad()
            x, y = x.to(device), y.to(device)   # x_shape = (batch,1,signal_len,1)
            y_numpy = y.detach().cpu().numpy()

            '#1 Recon.Loss ---------------------------------------------------------------------------------------------'

            z = encoder(x)
            x_hat = decoder(z)

            mse = criterion(x_hat,x)

            '#2 Shuffle Recon.Loss -------------------------------------------------------------------------------------'

            # 2-1  : 0~15(정상과 이상 모두 포함)까지의 label 중 한개 랜덤 선택
            random_label = np.random.choice(16, 1)
            x_choice = train_x[train_y == int(random_label)]
            y_choice = train_y[train_y == int(random_label)]

            # 2-2
            x_chocie_len = len(x_choice)
            sample_size = min(x_chocie_len, batch_size)
            shuffle = np.random.choice(list(range(len(x_choice))), sample_size, replace=False).astype(int) # replace=False -> 비복원추출

            x_sample = x_choice[shuffle] # x_chocie 최대 batch_size까지만 순서 섞어서 추출
            y_sample = y_choice[shuffle] # y_chocie 최대 batch_size까지만 순서 섞어서 추출

            x_sample_len = len(x_sample)

            x_sample_minus = np.arange(1, x_sample_len)
            change_order = np.append(x_sample_minus, 0)

            # x_sample_new -> x_sample에서 순서를 한 개씩 민 거, loss 계산용으로 encoder에 들어가기 전에 따로 만들어 둔 것
            x_sample_new = (x_sample[[change_order], :])
            x_sample_new = x_sample_new.reshape(x_sample_new.shape[1], x_sample_new.shape[0], x_sample_new.shape[2],1)

            x_sample_new = torch.Tensor(x_sample_new)
            x_sample_new = x_sample_new.to(device)

            # encode xclass to feature space
            x_sample = torch.Tensor(x_sample)
            x_sample = x_sample.to(device)
            x_sample = x_sample.reshape(x_sample.shape[0], 1, x_sample.shape[1],1)
            x_sample = encoder(x_sample)
            # print('xclass ',xclass.shape)

            x_sample = x_sample.detach().cpu().numpy()    # detach = torch에서는 tensor 연산을 모두 기록하고 하는데 연산 기록으로부터 분리한 tensor을 반환하는 method

            z_sample_new = (x_sample[[change_order], :])  # x_sample을 encoder 후 z를 순서 바꿈
            z_sample_new = np.squeeze(z_sample_new)

            z_sample_new = torch.Tensor(z_sample_new)
            z_sample_new = z_sample_new.to(device)

            x_sample_hat = decoder(z_sample_new)

            mse2 = criterion(x_sample_hat, x_sample_new) # 순서

            comb_loss = mse2 + mse
            comb_loss.backward()

            enc_optim.step()
            dec_optim.step()

            sum_loss += comb_loss.item() * x.size(0)
            mse_loss += mse.item() * x.size(0)
            mse2_loss += mse2.item() * x.size(0)

        sum_loss = sum_loss / len(train_loader)
        mse_loss = mse_loss / len(train_loader)
        mse2_loss = mse2_loss / len(train_loader)

        if epoch % 5 == 0:
            print('Epoch: {} \tSum Loss: {:.3f} \tmse loss: {:.3f} \tmse2 loss: {:.3f}'.format(epoch, sum_loss, mse_loss,mse2_loss))

    # model 저장
    torch.save(encoder.state_dict(), f'C:/Users/com/Desktop/pytorch/model/save/weak_imbalance/DeepSMOTE/signal/encoder/bal_enc.pth')
    torch.save(decoder.state_dict(), f'C:/Users/com/Desktop/pytorch/model/save/weak_imbalance/DeepSMOTE/signal/decoder/bal_dec.pth')

    # return x,x_hat,x_sample_new,x_sample_hat
# class 14개 사용
def Deep_train_14(encoder,decoder,learing_rate,epochs,batch_size,train_x,train_y,train_loader):

    criterion = nn.MSELoss()
    criterion = criterion.to(device)

    enc_optim = torch.optim.Adam(encoder.parameters(), lr=learing_rate)
    dec_optim = torch.optim.Adam(decoder.parameters(), lr=learing_rate)

    enc_optimizer = optim.Adam(encoder.parameters(), lr=learing_rate, weight_decay=0.0001)
    enc_scheduler = optim.lr_scheduler.CosineAnnealingLR(enc_optimizer, T_max=50, eta_min=0)

    dec_optimizer = optim.Adam(decoder.parameters(), lr=learing_rate, weight_decay=0.0001)
    dec_scheduler = optim.lr_scheduler.CosineAnnealingLR(dec_optimizer, T_max=50, eta_min=0)

    # enc_optim = torch.optim.Adam(encoder.parameters(), lr=learing_rate, betas=(0.5, 0.999))
    # dec_optim = torch.optim.Adam(decoder.parameters(), lr=learing_rate, betas=(0.5, 0.999))

    for epoch in range(epochs):
        sum_loss = 0.0
        mse_loss = 0.0
        mse2_loss = 0.0

        encoder.train()
        decoder.train()

        for x, y in train_loader:
            encoder.zero_grad()                 # zero_grad() : backpro 하기전에 gradients를 다시 zero로 setting
            decoder.zero_grad()
            x, y = x.to(device), y.to(device)   # x_shape = (batch,1,signal_len,1)
            y_numpy = y.detach().cpu().numpy()

            '#1 Recon.Loss ---------------------------------------------------------------------------------------------'

            z = encoder(x)
            x_hat = decoder(z)

            mse = criterion(x_hat,x)

            '#2 Shuffle Recon.Loss -------------------------------------------------------------------------------------'

            # 2-1  : 0~13(정상과 이상 모두 포함)까지의 label 중 한개 랜덤 선택
            random_label = np.random.choice(14, 1)
            x_choice = train_x[train_y == int(random_label)]
            y_choice = train_y[train_y == int(random_label)]

            # 2-2
            x_chocie_len = len(x_choice)
            sample_size = min(x_chocie_len, batch_size)
            shuffle = np.random.choice(list(range(len(x_choice))), sample_size, replace=False).astype(int) # replace=False -> 비복원추출

            x_sample = x_choice[shuffle] # x_chocie 최대 batch_size까지만 순서 섞어서 추출
            y_sample = y_choice[shuffle] # y_chocie 최대 batch_size까지만 순서 섞어서 추출

            x_sample_len = len(x_sample)

            x_sample_minus = np.arange(1, x_sample_len)
            change_order = np.append(x_sample_minus, 0)

            # x_sample_new -> x_sample에서 순서를 한 개씩 민 거, loss 계산용으로 encoder에 들어가기 전에 따로 만들어 둔 것
            x_sample_new = (x_sample[[change_order], :])
            x_sample_new = x_sample_new.reshape(x_sample_new.shape[1], x_sample_new.shape[0], x_sample_new.shape[2],1)

            x_sample_new = torch.Tensor(x_sample_new)
            x_sample_new = x_sample_new.to(device)

            # encode xclass to feature space
            x_sample = torch.Tensor(x_sample)
            x_sample = x_sample.to(device)
            x_sample = x_sample.reshape(x_sample.shape[0], 1, x_sample.shape[1],1)
            x_sample = encoder(x_sample)
            # print('xclass ',xclass.shape)

            x_sample = x_sample.detach().cpu().numpy()    # detach = torch에서는 tensor 연산을 모두 기록하고 하는데 연산 기록으로부터 분리한 tensor을 반환하는 method

            z_sample_new = (x_sample[[change_order], :])  # x_sample을 encoder 후 z를 순서 바꿈
            z_sample_new = np.squeeze(z_sample_new)

            z_sample_new = torch.Tensor(z_sample_new)
            z_sample_new = z_sample_new.to(device)

            x_sample_hat = decoder(z_sample_new)

            mse2 = criterion(x_sample_hat, x_sample_new) # 순서

            comb_loss = mse2 + mse
            comb_loss.backward()

            enc_optim.step()
            dec_optim.step()

            sum_loss += comb_loss.item() * x.size(0)
            mse_loss += mse.item() * x.size(0)
            mse2_loss += mse2.item() * x.size(0)

        enc_scheduler.step()    #scheduler는 epoch마다 step!
        dec_scheduler.step()    #scheduler는 epoch마다 step!

        sum_loss = sum_loss / len(train_loader)
        mse_loss = mse_loss / len(train_loader)
        mse2_loss = mse2_loss / len(train_loader)

        if epoch % 5 == 0:
            print('Epoch: {} \tSum Loss: {:.3f} \tmse loss: {:.3f} \tmse2 loss: {:.3f}'.format(epoch, sum_loss, mse_loss,mse2_loss))

    # model 저장
    torch.save(encoder.state_dict(), f'C:/Users/com/Desktop/pytorch/model/save/weak_imbalance/DeepSMOTE/signal/encoder/bal_enc.pth')
    torch.save(decoder.state_dict(), f'C:/Users/com/Desktop/pytorch/model/save/weak_imbalance/DeepSMOTE/signal/decoder/bal_dec.pth')

    # return x,x_hat,x_sample_new,x_sample_hat

def Agumentation_6(encoder,decoder,train_x,train_y,enc_type,dec_type,generated_num,k):
    train_x = train_x.reshape(train_x.shape[0],1,-1,1)

    #모델 경로 설정
    os.chdir('C:/Users/com/Desktop/pytorch/model/save/weak_imbalance/DeepSMOTE/signal/encoder')
    ENC_PATH = os.getcwd()
    enc_path = os.path.join(ENC_PATH, enc_type)

    os.chdir('C:/Users/com/Desktop/pytorch/model/save/weak_imbalance/DeepSMOTE/signal/decoder')
    DEC_PATH = os.getcwd()
    dec_path = os.path.join(DEC_PATH, dec_type)

    #모델의 가중치만 가져오기
    encoder.load_state_dict(torch.load(enc_path), strict=False)
    decoder.load_state_dict(torch.load(dec_path), strict=False)

    encoder.eval()
    decoder.eval()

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

        for i in range(1,len(labels)):
            xclass, yclass = Get_minor_class(train_x,train_y,i)
            xclass = torch.Tensor(xclass)
            xclass = xclass.to(device)
            xclass = encoder(xclass)
            xclass = xclass.detach().cpu().numpy()

            # n = (label_num[0] - label_num[i]) # 생성된 샘플 데이터와 원본 데이터를 합산한 데이터의 개수를 원본 major 갯수에 동일하게 하기 위해서
            n = generated_num #생성할 데이터 갯수

            xsamp, ysamp = G_SM1(xclass, yclass,k, n, i)
            ysamp = np.array(ysamp)

            '''to generate samples'''
            xsamp = torch.Tensor(xsamp)
            xsamp = xsamp.to(device)
            # xsamp = xsamp.view(xsamp.size()[0], xsamp.size()[1], 1, 1)
            # print(xsamp.size()) #torch.Size([10, 600, 1, 1])
            ximg = decoder(xsamp)

            ximg = ximg.detach().cpu().numpy()
            generated_x.append(ximg)
            generated_y.append(ysamp)

    total_generated_x = np.vstack(generated_x)
    total_generated_y = np.hstack(generated_y)

    total_generated_x = total_generated_x.reshape(total_generated_x.shape[0], -1)
    train_x = train_x.reshape(train_x.shape[0], -1)

    sum_x = np.vstack((total_generated_x, train_x))
    sum_y = np.hstack((total_generated_y, train_y))

    return total_generated_x,total_generated_y

#16 class 사용
def Agumentation_16(encoder,decoder,train_x,train_y,enc_type,dec_type,generated_num,k):
    train_x = train_x.reshape(train_x.shape[0],1,-1,1)

    #모델 경로 설정
    os.chdir('C:/Users/com/Desktop/pytorch/model/save/weak_imbalance/DeepSMOTE/signal/encoder')
    ENC_PATH = os.getcwd()
    enc_path = os.path.join(ENC_PATH, enc_type)

    os.chdir('C:/Users/com/Desktop/pytorch/model/save/weak_imbalance/DeepSMOTE/signal/decoder')
    DEC_PATH = os.getcwd()
    dec_path = os.path.join(DEC_PATH, dec_type)

    #모델의 가중치만 가져오기
    encoder.load_state_dict(torch.load(enc_path), strict=False)
    decoder.load_state_dict(torch.load(dec_path), strict=False)

    encoder.eval()
    decoder.eval()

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

        for i in range(1,len(labels)):
            xclass, yclass = Get_minor_class(train_x,train_y,i)
            xclass = torch.Tensor(xclass)
            xclass = xclass.to(device)
            xclass = encoder(xclass)
            xclass = xclass.detach().cpu().numpy()

            # n = (label_num[0] - label_num[i]) # 생성된 샘플 데이터와 원본 데이터를 합산한 데이터의 개수를 원본 major 갯수에 동일하게 하기 위해서
            n = generated_num #생성할 데이터 갯수

            xsamp, ysamp = G_SM1(xclass, yclass,k, n, i)
            ysamp = np.array(ysamp)

            '''to generate samples'''
            xsamp = torch.Tensor(xsamp)
            xsamp = xsamp.to(device)
            # xsamp = xsamp.view(xsamp.size()[0], xsamp.size()[1], 1, 1)
            # print(xsamp.size()) #torch.Size([10, 600, 1, 1])
            ximg = decoder(xsamp)

            ximg = ximg.detach().cpu().numpy()
            generated_x.append(ximg)
            generated_y.append(ysamp)

    total_generated_x = np.vstack(generated_x)
    total_generated_y = np.hstack(generated_y)

    total_generated_x = total_generated_x.reshape(total_generated_x.shape[0], -1)
    train_x = train_x.reshape(train_x.shape[0], -1)

    sum_x = np.vstack((total_generated_x, train_x))
    sum_y = np.hstack((total_generated_y, train_y))

    return total_generated_x,total_generated_y

#7 class 사용
def Agumentation_7(encoder,decoder,train_x,train_y,enc_type,dec_type,generated_num,k):
    train_x = train_x.reshape(train_x.shape[0],1,-1,1)

    #모델 경로 설정
    os.chdir('C:/Users/com/Desktop/pytorch/model/save/weak_imbalance/DeepSMOTE/signal/encoder')
    ENC_PATH = os.getcwd()
    enc_path = os.path.join(ENC_PATH, enc_type)

    os.chdir('C:/Users/com/Desktop/pytorch/model/save/weak_imbalance/DeepSMOTE/signal/decoder')
    DEC_PATH = os.getcwd()
    dec_path = os.path.join(DEC_PATH, dec_type)

    #모델의 가중치만 가져오기
    encoder.load_state_dict(torch.load(enc_path), strict=False)
    decoder.load_state_dict(torch.load(dec_path), strict=False)

    encoder.eval()
    decoder.eval()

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

        for i in range(1,len(labels)):
            xclass, yclass = Get_minor_class(train_x,train_y,i)
            xclass = torch.Tensor(xclass)
            xclass = xclass.to(device)
            xclass = encoder(xclass)
            xclass = xclass.detach().cpu().numpy()

            # n = (label_num[0] - label_num[i]) # 생성된 샘플 데이터와 원본 데이터를 합산한 데이터의 개수를 원본 major 갯수에 동일하게 하기 위해서
            n = generated_num #생성할 데이터 갯수

            xsamp, ysamp = G_SM1(xclass, yclass,k, n, i)
            ysamp = np.array(ysamp)

            '''to generate samples'''
            xsamp = torch.Tensor(xsamp)
            xsamp = xsamp.to(device)
            # xsamp = xsamp.view(xsamp.size()[0], xsamp.size()[1], 1, 1)
            # print(xsamp.size()) #torch.Size([10, 600, 1, 1])
            ximg = decoder(xsamp)

            ximg = ximg.detach().cpu().numpy()
            generated_x.append(ximg)
            generated_y.append(ysamp)

    total_generated_x = np.vstack(generated_x)
    total_generated_y = np.hstack(generated_y)

    total_generated_x = total_generated_x.reshape(total_generated_x.shape[0], -1)
    train_x = train_x.reshape(train_x.shape[0], -1)

    sum_x = np.vstack((total_generated_x, train_x))
    sum_y = np.hstack((total_generated_y, train_y))

    return total_generated_x,total_generated_y

#14 class 사용
def Agumentation_14(encoder,decoder,train_x,train_y,enc_type,dec_type,generated_num,k):
    train_x = train_x.reshape(train_x.shape[0],1,-1,1)

    #모델 경로 설정
    os.chdir('C:/Users/com/Desktop/pytorch/model/save/weak_imbalance/DeepSMOTE/signal/encoder')
    ENC_PATH = os.getcwd()
    enc_path = os.path.join(ENC_PATH, enc_type)

    os.chdir('C:/Users/com/Desktop/pytorch/model/save/weak_imbalance/DeepSMOTE/signal/decoder')
    DEC_PATH = os.getcwd()
    dec_path = os.path.join(DEC_PATH, dec_type)

    #모델의 가중치만 가져오기
    encoder.load_state_dict(torch.load(enc_path), strict=False)
    decoder.load_state_dict(torch.load(dec_path), strict=False)

    encoder.eval()
    decoder.eval()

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

        for i in range(1,len(labels)):
            xclass, yclass = Get_minor_class(train_x,train_y,i)
            xclass = torch.Tensor(xclass)
            xclass = xclass.to(device)
            xclass = encoder(xclass)
            xclass = xclass.detach().cpu().numpy()

            # n = (label_num[0] - label_num[i]) # 생성된 샘플 데이터와 원본 데이터를 합산한 데이터의 개수를 원본 major 갯수에 동일하게 하기 위해서
            n = generated_num #생성할 데이터 갯수

            xsamp, ysamp = G_SM1(xclass, yclass,k, n, i)
            ysamp = np.array(ysamp)

            '''to generate samples'''
            xsamp = torch.Tensor(xsamp)
            xsamp = xsamp.to(device)
            # xsamp = xsamp.view(xsamp.size()[0], xsamp.size()[1], 1, 1)
            # print(xsamp.size()) #torch.Size([10, 600, 1, 1])
            ximg = decoder(xsamp)

            ximg = ximg.detach().cpu().numpy()
            generated_x.append(ximg)
            generated_y.append(ysamp)

    total_generated_x = np.vstack(generated_x)
    total_generated_y = np.hstack(generated_y)

    total_generated_x = total_generated_x.reshape(total_generated_x.shape[0], -1)
    train_x = train_x.reshape(train_x.shape[0], -1)

    sum_x = np.vstack((total_generated_x, train_x))
    sum_y = np.hstack((total_generated_y, train_y))

    return total_generated_x,total_generated_y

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
