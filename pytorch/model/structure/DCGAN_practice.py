import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import os
import pandas as pd
import time
import os.path
import glob
import PIL
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from torchvision.utils import make_grid
from matplotlib import pyplot as plt
import random
import math
import gc
from PIL import Image
from sklearn.preprocessing import MaxAbsScaler
import imageio
import pickle

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
#네트워크 구성 순서 - Convolution - Batch Normalization - Activation - Dropout - Pooling

# nn.ConvTranspose2d(n_channels, out_channels, kernel_size, stride=1, padding=0, output_padding=0,) , padding = 1 -> 외곽을 0으로 한겹
class Generator(nn.Module):
    def __init__(self):
        super(Generator,self).__init__()
        self.n_features = 128
        self.conv = nn.Sequential(
                nn.ConvTranspose2d(self.n_features,256,4,1, bias=False),
                nn.LeakyReLU(0.2),
                nn.Dropout(0.5),

                nn.ConvTranspose2d(256, 128, 5, 3, bias=False),
                nn.LeakyReLU(0.2),
                nn.Dropout(0.5),

                nn.ConvTranspose2d(128, 64, 4, 2, bias=False),
                nn.LeakyReLU(0.2),
                nn.Dropout(0.5),

                nn.ConvTranspose2d(64, 32, 4, 2,0,1, bias=False),
                nn.LeakyReLU(0.2),
                nn.Dropout(0.5),

                nn.ConvTranspose2d(32, 1, 4, 2, bias=False),
                nn.Tanh())

    def forward(self, x):
        x=x.view(-1,self.n_features,1,1)
        x=self.conv(x)
        return x

# nn.Conv2d(in_channels, out_channels, 필터 사이즈, stride=1, padding=0,)
class Discriminator(nn.Module):
    def __init__(self):
        super(Discriminator,self).__init__()
        self.conv = nn.Sequential(
                     nn.Conv2d(1, 32,7,4,1, bias=False),
                     nn.LeakyReLU(0.2),
                     nn.Dropout(0.5),

                     nn.Conv2d(32, 64, 5,3,1, bias=False),
                     nn.LeakyReLU(0.2),
                     nn.Dropout(0.5),

                     nn.Conv2d(64, 128, 4,2,0, bias=False),
                     nn.LeakyReLU(0.2),
                     nn.Dropout(0.5),

                     nn.Conv2d(128, 256, 3,1,0, bias=False),
                     nn.LeakyReLU(0.2),
                     nn.Dropout(0.5),

                     nn.Conv2d(256, 1, 2,1,0, bias=True),
                     nn.Sigmoid())

    def forward(self, x):
        x=self.conv(x)
        return x.view(-1,1)

# latent variable 및 label 정의
def noise(n,n_features=128):
    # data = (torch.randn(n, n_features))
    # data = (torch.rand(n, n_features)) # input 0~1값
    a = np.random.randn(n, n_features).astype('float32')  # 넘파이 정규분포 난수 생성
    #
    transformer = MaxAbsScaler().fit(a)                   # range[-1 ,1]
    a_1 = transformer.transform(a)

    data = torch.from_numpy(a_1)                          # numpy to tensor
    return data.to(device)

def label_ones(size):
    data = torch.ones(size,1)
    return data.to(device)

def label_zeros(size):
    data = torch.zeros(size,1)
    return data.to(device)

#  train G -> loss = criterion(D(G(z), 1)
def train_G(optimizer, fake_data):
    n=fake_data.size(0)
    optimizer.zero_grad() # 그래디언트를 0으로 초기화하는 목적 -> 토치의 미분값이 누적되는 특징을 막기 위해서
    prediction = discriminator(fake_data)
    loss = criterion(prediction, label_ones(n))
    loss.backward()
    optimizer.step()
    return loss.item()  #tensor.item() -> tensor에 저장된 값 그자체만 가져오는 방법

#  Train D -> loss = criterion(D(x), 1) + criterion(D(G(z), 0)
def train_D(optimizer, real_data, fake_data):
    n = real_data.size(0)
    optimizer.zero_grad()
    prediction_real = discriminator(real_data)
    real_loss = criterion(prediction_real, label_ones(n))
    prediction_fake = discriminator(fake_data)
    fake_loss = criterion(prediction_fake,label_zeros(n))
    loss = (real_loss + fake_loss) / 2
    loss.backward()
    optimizer.step()
    return loss.item() #tensor.item() -> tensor에 저장된 값 그자체만 가져오는 방법

def Train_GAN(Batch_num,data_sample_size,Trainloader,test_num,epochs,check_epochs,save_path):
    g_losses = []  # loss function과 이미지 저장을 위한 빈 리스트 생성
    d_losses = []
    test_imgs = []
    pred_real_img = []
    pred_test_img = []  # test_image를 D에 넣었을 때 output

    test_noise = noise(test_num)
    test_len = len(test_noise)
    # batch_number = len(Batch_num)  # len(trainloader) = batch 갯수
    batch_number = len(Batch_num)
    sample_size = len(data_sample_size)

    test_start_time = time.time()

    for epoch in range(epochs):
        g_loss = 0.0
        d_loss = 0.0
        for data in Trainloader:
            real_imgs=data
            n=len(real_imgs)    # n = batch size
            fake_data = generator(noise(n)).detach() #detach()-> 불필요한 requires_grad를 비활성화함 -> gradient 추적 x
            real_data = real_imgs.to(device)
            d_loss+=train_D(d_optim,real_data,fake_data)
            fake_data = generator(noise(n))
            g_loss+=train_G(g_optim,fake_data)

        if epoch % check_epochs == 0:
            #test input으로 모델 검증
            test_img = generator(test_noise).detach().cpu()  # test_img = G의 성능을 확인하기 위한 test용 이미지
            # img = make_grid(img)
            test_imgs.append(test_img)

            test_data = test_img.to(device)
            pred_test_image = discriminator(test_data).detach().cpu()
            pred_test_img.append(pred_test_image)

            pred_real_image = discriminator(real_data).detach().cpu()
            pred_real_img.append(pred_real_image)

            a = round(g_loss / batch_number, 2) #소수점 지정
            b = round(g_loss / batch_number, 2)

            g_losses.append(a)
            d_losses.append(b)

            print('epoch {} -> g_loss:{:.2f} / d_loss:{:.2f} / D(G(Z)):{:.2f} / D(x):{:.2f}'.format(epoch, g_loss/batch_number, d_loss/batch_number,pred_test_image.mean(),pred_real_image.mean() )) #3f ->소수점 셋째자리까지
            # torchvision.utils.save_image(test_img,'C:/Users/com/Desktop/pytorch/image/vanila_gan_spec_image/image_at_epoch_{:04d}.png'.format(epoch))
            # 이미지 한번에 찍기
            rows = int(test_len**(1/2))
            cols = int(test_len**(1/2))
            axes=[]

            fig=plt.figure(dpi=300)

            for i in range(rows*cols):
                axes.append(fig.add_subplot(rows, cols, i+1))
                # subplot_title=("Subplot"+str(a))
                # axes[-1].set_title(subplot_title)
                plt.imshow(test_img[i][0])
                plt.axis('off')

            plt.ioff()
            plt.savefig(save_path +'/sample_len_at_epoch_{:04d}_{:04d}.png'.format(sample_size,epoch))
            plt.close()

    total_time = time.time() - test_start_time
    print(total_time / 60, '분')

    return g_losses,d_losses,test_imgs,pred_real_img,pred_test_img

# 모델 정의
generator = Generator().to(device)
discriminator = Discriminator().to(device)

# 손실 함수 및 최적화 기법 정의
g_optim = optim.Adam(generator.parameters(), lr= 2e-4)      # generator.parameters() -> G의 파라미터만 학습함
d_optim = optim.Adam(discriminator.parameters(), lr= 2e-4)  # discriminator.parameters() -> D의 파라미터만 학습함

#loss 함수
criterion = nn.BCELoss()
