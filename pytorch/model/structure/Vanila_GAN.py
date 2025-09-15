
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import numpy as np
import os
import pandas as pd
import time
import os.path
import glob
import PIL
from torch.utils.data import DataLoader
from torchvision.utils import make_grid
from matplotlib import pyplot as plt
import random
from torchvision import datasets, transforms
from PIL import Image
import imageio
import pickle

#OverflowError: cannot serialize a bytes object larger than 4 GiB
#pickle.dump(d, open("file", 'w'), protocol=4)
#RuntimeError: CUDA out of memory 해결방안
import gc

#토치에서 tensor 연산에 gpu 사용 할당하기
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

class Generator(nn.Module):
    def __init__(self):
        super(Generator,self).__init__()
        self.n_features = 128
        self.n_out = 1*256*256
        self.linear = nn.Sequential(
                nn.Linear(self.n_features,256),
#                nn.LeakyReLU(0.2),  # (0.2) = 기울기
                nn.Tanh(),
                nn.Linear(256,512),
                nn.Tanh(),
#                nn.LeakyReLU(0.2),
                nn.Linear(512, 1024),
                nn.Tanh(),
                # nn.LeakyReLU(0.2),
                # nn.Linear(1024*2, 1024*4),
 #               nn.LeakyReLU(0.2),
                nn.Linear(1024, 2048),
                nn.Tanh(),
                nn.Linear(2048, self.n_out),
                nn.Tanh())

    def forward(self, x):
        x=self.linear(x)
        x=x.view(-1,1,256,256) # input x(128차원 벡터)가 정의된 linear를 거쳐 (256*256)의 이미지로 output
        return x

class Discriminator(nn.Module):
    def __init__(self):
        super(Discriminator,self).__init__()
        self.n_in = 1*256*256
        self.n_out = 1
        self.linear = nn.Sequential(
                    nn.Linear(self.n_in, 1024),
                    nn.Tanh(),                      #원래 nn.LeakyReLU(0.2),
                    nn.Dropout(0.3),
                    nn.Linear(1024, 512),
                    nn.Tanh(),
                    nn.Dropout(0.3),
                    # nn.Linear(1024*2, 1024),
                    # nn.LeakyReLU(0.2),
                    # nn.Dropout(0.3),
                    nn.Linear(512, 256),
                    nn.Tanh(),
                    nn.Dropout(0.3),
                    nn.Linear(256, self.n_out),
                    nn.Sigmoid())

    def forward(self, x):
        x = x.view(-1, 1*256*256)  # -> flatten 역할
        x = self.linear(x)
        return x

# latent variable 및 label 정의
def noise(n,n_features=128):
    data = 255*(torch.randn(n, n_features))
    return data.to(device)

def label_ones(size):
    data = torch.ones(size,1)
    return data.to(device)

def label_zeros(size):
    data = torch.zeros(size,1)
    return data.to(device)

#  train G -> loss = criterion(D(G(z), 1)
def train_generator(optimizer, fake_data):
    n=fake_data.size(0)
    optimizer.zero_grad() # 그래디언트를 0으로 초기화하는 목적 -> 토치의 미분값이 누적되는 특징을 막기 위해서
    prediction = discriminator(fake_data)
    loss = criterion(prediction, label_ones(n))
    loss.backward()
    optimizer.step()
    return loss.item()

#  Train D -> loss = criterion(D(x), 1) + criterion(D(G(z), 1)
def train_discriminator(optimizer, real_data, fake_data):
    n = real_data.size(0)
    optimizer.zero_grad()
    prediction_real = discriminator(real_data)
    real_loss = criterion(prediction_real, label_ones(n))
    prediction_fake = discriminator(fake_data)
    fake_loss = criterion(prediction_fake,label_zeros(n))
    loss = (real_loss + fake_loss)
    loss.backward()
    optimizer.step()
    return loss.item() #tensor.item() -> tensor에 저장된 값 그자체만 가져오는 방법

##=========================================================================

# 모델 정의
generator = Generator().to(device)
discriminator = Discriminator().to(device)

# 손실 함수 및 최적화 기법 정의
g_optim = optim.Adam(generator.parameters(), lr= 2e-4)      # generator.parameters() -> G의 파라미터만 학습함
d_optim = optim.Adam(discriminator.parameters(), lr= 2e-4)  # discriminator.parameters() -> D의 파라미터만 학습함

#loss 함수
criterion = nn.BCELoss()

