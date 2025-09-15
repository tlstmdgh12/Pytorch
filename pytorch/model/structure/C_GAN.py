import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
import os
import time
import random
import gc
import csv
import model.structure.CNN as Cnn
import load.Data_load as load
from torchvision.utils import make_grid
from matplotlib import pyplot as plt
from sklearn.preprocessing import MaxAbsScaler
from sklearn.preprocessing import MinMaxScaler
from torchsummary import summary
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
# scaler = MinMaxScaler() # 0~1 정규화

def weights_init(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find('BatchNorm') != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)

'## 1D Structure(Batch_size, channel_size, lengh)------------------------------------------------------------------------'

class Generator1_1(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer_x = nn.Sequential(
            #input 1->128
            nn.ConvTranspose1d(100, 128, 128, 1, 0, bias=False),
            # nn.BatchNorm1d(128),
            nn.ReLU(True),
            # nn.LeakyReLU(0.2),
            nn.Dropout(0.5))

        self.layer_y = nn.Sequential(
            #input 1->128
            nn.ConvTranspose1d(7, 128, 128, 1, 0, bias=False),
            # nn.BatchNorm1d(128),
            nn.ReLU(True),
            # nn.LeakyReLU(0.2),
            nn.Dropout(0.5))

        self.layer_xy = nn.Sequential(
            # input 128->256
            nn.ConvTranspose1d(256, 128, 4, 2, 1, bias=False),
            # nn.BatchNorm1d(64),
            nn.ReLU(True),
            # nn.LeakyReLU(0.2),
            nn.Dropout(0.5),

            # input 256->512
            nn.ConvTranspose1d(128, 64, 4, 2, 1, bias=False),
            # nn.BatchNorm1d(32),
            nn.ReLU(True),
            # nn.LeakyReLU(0.2),
            nn.Dropout(0.5),

            # input 512->2048
            nn.ConvTranspose1d(64, 32, 6, 4, 1,0, bias=False),
            # nn.BatchNorm1d(16),
            nn.ReLU(True),
            # nn.LeakyReLU(0.2),
            nn.Dropout(0.5),

            # input 2048->10240
            nn.ConvTranspose1d(32, 1, 7, 5, 1,0, bias=False),
            nn.Tanh())

    def forward(self, x,y):
        x = self.layer_x(x)
        y = self.layer_y(y)

        # concat x and y
        xy = torch.cat([x, y], dim=1)
        xy = self.layer_xy(xy)

        return xy
class Discriminator1_1(nn.Module):
    def __init__(self):
        super().__init__()

        self.layer_x = nn.Sequential(
            # size 10240 -> 2048
            nn.Conv1d(1, 16, kernel_size=7, stride=5, padding=1, bias=False),
            # nn.BatchNorm1d(16),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.5))

        self.layer_y = nn.Sequential(
            # size 10240 -> 2048
            nn.Conv1d(7, 16, kernel_size=7, stride=5, padding=1, bias=False),
            # nn.BatchNorm1d(16),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.5))

        self.layer_xy = nn.Sequential(
            # size 2048 -> 512
            nn.Conv1d(32, 64, kernel_size=6, stride=4, padding=1, bias=False),
            # nn.BatchNorm1d(32),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.5),

            # size 512 -> 256
            nn.Conv1d(64, 128, kernel_size=4, stride=2, padding=1, bias=False),
            # nn.BatchNorm1d(64),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.5),

            # size 256 -> 128
            nn.Conv1d(128, 128, kernel_size=4,stride=2, padding=1, bias=False),
            # nn.BatchNorm1d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.5),

            # size 128-> 1
            nn.Conv1d(128, 1, kernel_size=128, stride=1, padding=0, bias=False),
            nn.Sigmoid())

    def forward(self, x, y):
        x = self.layer_x(x)
        y = self.layer_y(y)

        # concat image layer and label layer output
        xy = torch.cat([x, y], dim=1)
        xy = self.layer_xy(xy)
        return xy

class Generator1_2(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer_x = nn.Sequential(
            #input 1->128
            nn.ConvTranspose1d(100, 128, 128, 1, 0, bias=False),
            # nn.BatchNorm1d(128),
            nn.ReLU(True),
            # nn.LeakyReLU(0.2),
            nn.Dropout(0.5))

        self.layer_y = nn.Sequential(
            #input 1->128
            nn.ConvTranspose1d(7, 128, 128, 1, 0, bias=False),
            # nn.BatchNorm1d(128),
            nn.ReLU(True),
            # nn.LeakyReLU(0.2),
            nn.Dropout(0.5))

        self.layer_xy = nn.Sequential(
            # input 128->256
            nn.ConvTranspose1d(256, 128, 4, 2, 1, bias=False),
            # nn.BatchNorm1d(128),
            nn.ReLU(True),
            # nn.LeakyReLU(0.2),
            nn.Dropout(0.5),

            # input 256->512
            nn.ConvTranspose1d(128, 64, 4, 2, 1, bias=False),
            # nn.BatchNorm1d(64),
            nn.ReLU(True),
            # nn.LeakyReLU(0.2),
            nn.Dropout(0.5),

            # input 512->2048
            nn.ConvTranspose1d(64, 32, 6, 4, 1,0, bias=False),
            # nn.BatchNorm1d(32),
            nn.ReLU(True),
            # nn.LeakyReLU(0.2),
            nn.Dropout(0.5),

            # input 2048->10240
            nn.ConvTranspose1d(32, 1, 7, 5, 1,0, bias=False),
            nn.Tanh())

    def forward(self, x,y):
        x = self.layer_x(x)
        y = self.layer_y(y)

        # concat x and y
        xy = torch.cat([x, y], dim=1)
        xy = self.layer_xy(xy)

        return xy
class Discriminator1_2(nn.Module):
    def __init__(self):
        super().__init__()

        self.layer_x = nn.Sequential(
            # size 10240 -> 2048
            nn.Conv1d(1, 16, kernel_size=7, stride=5, padding=1, bias=False),
            # nn.BatchNorm1d(16),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.5))

        self.layer_y = nn.Sequential(
            # size 10240 -> 2048
            nn.Conv1d(7, 16, kernel_size=7, stride=5, padding=1, bias=False),
            # nn.BatchNorm1d(16),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.5))

        self.layer_xy = nn.Sequential(
            # size 2048 -> 512
            nn.Conv1d(32, 64, kernel_size=6, stride=4, padding=1, bias=False),
            # nn.BatchNorm1d(64),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.5),

            # size 512 -> 256
            nn.Conv1d(64, 128, kernel_size=4, stride=2, padding=1, bias=False),
            # nn.BatchNorm1d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.5),

            # size 256 -> 128
            nn.Conv1d(128, 128, kernel_size=4,stride=2, padding=1, bias=False),
            # nn.BatchNorm1d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.5),

            # size 128-> 1
            nn.Conv1d(128, 1, kernel_size=128, stride=1, padding=0, bias=False),
            nn.Sigmoid())

    def forward(self, x, y):
        x = self.layer_x(x)
        y = self.layer_y(y)

        # concat image layer and label layer output
        xy = torch.cat([x, y], dim=1)
        xy = self.layer_xy(xy)
        return xy

class Generator2(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer_x = nn.Sequential(

            #input 1->128
            nn.ConvTranspose1d(100, 256, 128, 1, 0, bias=False),
            nn.BatchNorm1d(256),
            nn.ReLU(True),
            # nn.LeakyReLU(0.2),
            # nn.Dropout(0.5),

            # input 128->256
            nn.ConvTranspose1d(256, 128, 4, 2, 1, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(True),)
            # nn.LeakyReLU(0.2),
            # nn.Dropout(0.5))

        self.layer_y = nn.Sequential(
            # input 1->128
            nn.ConvTranspose1d(7, 256, 128, 1, 0, bias=False),
            nn.BatchNorm1d(256),
            nn.ReLU(True),
            # nn.LeakyReLU(0.2),
            # nn.Dropout(0.5),

            # input 128->256
            nn.ConvTranspose1d(256, 128, 4, 2, 1, bias=False),
            # nn.BatchNorm1d(128),
            nn.ReLU(True),)
            # nn.LeakyReLU(0.2),
            # nn.Dropout(0.5))

        self.layer_xy = nn.Sequential(

            # input 256->512
            nn.ConvTranspose1d(256, 128, 4, 2, 1, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(True),
            # nn.LeakyReLU(0.2),
            # nn.Dropout(0.5),

            # input 512->2048
            nn.ConvTranspose1d(128, 64, 6, 4, 1,0, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(True),
            # nn.LeakyReLU(0.2),
            # nn.Dropout(0.5),

            # input 2048->10240
            nn.ConvTranspose1d(64, 1, 7, 5, 1,0, bias=False),
            nn.Tanh())

    def forward(self, x,y):
        x = self.layer_x(x)

        y = self.layer_y(y)

        # concat x and y
        xy = torch.cat([x, y], dim=1)
        xy = self.layer_xy(xy)
        return xy
class Discriminator2(nn.Module):
    def __init__(self):
        super().__init__()

        self.layer_x = nn.Sequential(
            # size 10240 -> 2048
            nn.Conv1d(1, 16, kernel_size=7, stride=5, padding=1, bias=False),
            nn.BatchNorm1d(16),
            nn.LeakyReLU(0.2, inplace=True),
            # nn.Dropout(0.5),

            # size 2048 -> 512
            nn.Conv1d(16, 32, kernel_size=6, stride=4, padding=1, bias=False),
            nn.BatchNorm1d(32),
            nn.LeakyReLU(0.2, inplace=True),)
            # nn.Dropout(0.5),)

        self.layer_y = nn.Sequential(
            # size 10240 -> 2048
            nn.Conv1d(7, 16, kernel_size=7, stride=5, padding=1, bias=False),
            nn.BatchNorm1d(16),
            nn.LeakyReLU(0.2, inplace=True),
            # nn.Dropout(0.5),

            # size 2048 -> 512
            nn.Conv1d(16, 32, kernel_size=6, stride=4, padding=1, bias=False),
            nn.BatchNorm1d(32),
            nn.LeakyReLU(0.2, inplace=True),)
            # nn.Dropout(0.5),)

        self.layer_xy = nn.Sequential(

            # size 512 -> 256
            nn.Conv1d(64, 128, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.2, inplace=True),
            # nn.Dropout(0.5),

            # size 256 -> 128
            nn.Conv1d(128, 128, kernel_size=4,stride=2, padding=1, bias=False),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.2, inplace=True),
            # nn.Dropout(0.5),

            # size 128-> 1
            nn.Conv1d(128, 1, kernel_size=128, stride=1, padding=0, bias=False),
            nn.Sigmoid())

    def forward(self, x, y):
        x = self.layer_x(x)
        y = self.layer_y(y)

        # concat image layer and label layer output
        xy = torch.cat([x, y], dim=1)
        xy = self.layer_xy(xy)
        return xy

class Generator3(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer_x = nn.Sequential(
            #input 1->128
            nn.ConvTranspose1d(100, 128, 128, 1, 0, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(True),
            # nn.LeakyReLU(0.2),
            nn.Dropout(0.5),

            # input 128->256
            nn.ConvTranspose1d(128, 64, 4, 2, 1, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(True),
            # nn.LeakyReLU(0.2),
            nn.Dropout(0.5),

            # input 256->512
            nn.ConvTranspose1d(64, 32, 4, 2, 1, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(True),
            # nn.LeakyReLU(0.2),
            nn.Dropout(0.5))

        self.layer_y = nn.Sequential(
            # input 1->128
            nn.ConvTranspose1d(7, 128, 128, 1, 0, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(True),
            # nn.LeakyReLU(0.2),
            nn.Dropout(0.5),

            # input 128->256
            nn.ConvTranspose1d(128, 64, 4, 2, 1, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(True),
            # nn.LeakyReLU(0.2),
            nn.Dropout(0.5),

            # input 256->512
            nn.ConvTranspose1d(64, 32, 4, 2, 1, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(True),
            # nn.LeakyReLU(0.2),
            nn.Dropout(0.5))

        self.layer_xy = nn.Sequential(

            # input 512->2048
            nn.ConvTranspose1d(64, 32, 6, 4, 1,0, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(True),
            # nn.LeakyReLU(0.2),
            nn.Dropout(0.5),

            # input 2048->10240
            nn.ConvTranspose1d(32, 1, 7, 5, 1,0, bias=False),
            nn.Tanh())

    def forward(self, x,y):
        x = self.layer_x(x)

        y = self.layer_y(y)

        # concat x and y
        xy = torch.cat([x, y], dim=1)
        xy = self.layer_xy(xy)
        return xy
class Discriminator3(nn.Module):
    def __init__(self):
        super().__init__()

        self.layer_x = nn.Sequential(
            # size 10240 -> 2048
            nn.Conv1d(1, 16, kernel_size=7, stride=5, padding=1, bias=False),
            # nn.BatchNorm1d(16),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.5),

            # size 2048 -> 512
            nn.Conv1d(16, 32, kernel_size=6, stride=4, padding=1, bias=False),
            # nn.BatchNorm1d(32),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.5),

            # size 512 -> 256
            nn.Conv1d(32, 64, kernel_size=4, stride=2, padding=1, bias=False),
            # nn.BatchNorm1d(64),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.5))

        self.layer_y = nn.Sequential(
            # size 10240 -> 2048
            nn.Conv1d(7, 16, kernel_size=7, stride=5, padding=1, bias=False),
            # nn.BatchNorm1d(16),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.5),

            # size 2048 -> 512
            nn.Conv1d(16, 32, kernel_size=6, stride=4, padding=1, bias=False),
            # nn.BatchNorm1d(32),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.5),

            # size 512 -> 256
            nn.Conv1d(32, 64, kernel_size=4, stride=2, padding=1, bias=False),
            # nn.BatchNorm1d(64),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.5))


        self.layer_xy = nn.Sequential(
            # size 256 -> 128
            nn.Conv1d(128, 128, kernel_size=4,stride=2, padding=1, bias=False),
            # nn.BatchNorm1d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.5),

            # size 128-> 1
            nn.Conv1d(128, 1, kernel_size=128, stride=1, padding=0, bias=False),
            nn.Sigmoid())

    def forward(self, x, y):
        x = self.layer_x(x)
        y = self.layer_y(y)

        # concat image layer and label layer output
        xy = torch.cat([x, y], dim=1)
        xy = self.layer_xy(xy)
        return xy

# G = Generator2().to(device)
# D = Discriminator2().to(device)

# summary(G, input_size=(100,1),(7))
# summary(D, input_size=(1,10240),(7,10240))

'## data loader---------------------------------------------------------------------------------------------------------'
def data_loader(data_path,major_size,s_minor_size,w_minor_size,batch_size,sample_len,seed):
    Major_x, Major_y = load.ONE_sample_Read('D:/Data/signal_data/array/normalization/10240')
    Major_x = Major_x[:major_size]
    Major_y = Major_y[:major_size]

    S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y = load.ONE_mi_sample_Read(data_path,1,s_minor_size,w_minor_size,sample_len,seed)  # 97,3 data_path ='D:/Data/signal_data/csv/normalization/10240'

    Train_x, Train_y, Test_x, Test_y = Cnn.One_all_data_split(Major_x, Major_y, S_Minor_x, S_Minor_y, W_Minor_x,W_Minor_y, 7, 7, 1)

    # x = np.concatenate((Major_x,S_Minor_x,W_Minor_x))
    # y = np.concatenate((Major_y, S_Minor_y, W_Minor_y))

    Train_x = Train_x.reshape(Train_x.shape[0], 1, sample_len)  # x=(batch_size, channel, signel_len)
    trainset, train_loader = Cnn.OneD_Data_trainloader(Train_x, Train_y, batch_size, 1)

    return train_loader

#save model and G(img)
def Train_and_save(sample_len,batch_size,epochs,train_loader,save_loss):

    '#1 Setting---------------------------------------------------------------------------------------------------------'
    netG = Generator2().to(device)
    netD = Discriminator2().to(device)

    netD.apply(weights_init)
    netG.apply(weights_init)

    criterion = nn.BCELoss()

    optimizerD = optim.Adam(netD.parameters(), lr=1e-4, betas=(0.5, 0.999))
    optimizerG = optim.Adam(netG.parameters(), lr=1e-4, betas=(0.5, 0.999))
    # optimizerD = optim.Adam(netD.parameters(), lr=1e-4)
    # optimizerG = optim.Adam(netG.parameters(), lr=1e-4)

    # G의 input이 될 condition variable(labels) 생성기 - size(7,7)
    onehot = torch.zeros(7, 7).scatter_(1, torch.tensor([0, 1, 2, 3, 4, 5, 6]).view(7, 1), 1)  # scatter_()

    # D의 input이 될 condition variable(labels) 생성기 - size(6,6,10240)
    fill = torch.zeros([7, 7, sample_len])
    for i in range(7):
        fill[i, i, :] = 1


    '#2 Train GAN ------------------------------------------------------------------------------------------------------'
    loss_D = []
    loss_G = []
    D_X = []
    D_G_Z = []
    index = []

    for epoch in range(epochs):
        for x, y_labels in train_loader:

            ##2-1 real_signal과 그와 대응되는 condition(y) 생성 -----------------------------------------------------------
            real_signal = x.to(device)
            real_signal = real_signal.view(-1, 1, sample_len)  # real_signal=(batch_size, 1, sample_len)

            real_signal_condition = fill[y_labels].to(device)  # real_signal_condition = (batch_size, 클래스 갯수, sample_len)

            batch_size = real_signal.size(0)

            real_label = torch.full((batch_size,), 1., dtype=torch.float, device=device)
            fake_label = torch.full((batch_size,), 0., dtype=torch.float, device=device)

            ##2-2 fake에 해당되는 latent variable과 그와 대응되는 condition(y) 생성------------------------------------------

            ### latent variable(z), ramdom condition(y)
            z = torch.randn(batch_size, 100, 1, device=device)
            condition_gen = (torch.rand(batch_size, 1) * 7).type(torch.LongTensor).squeeze() #배치 사이즈만큼 condition(label) 랜덤으로 생성

            ### condition_gen(ramdom condition(y))을 G에 들어갈 수 있는 shape으로 변형 -> shape(batch_size,클래스 갯수,1)
            G_condition = onehot[condition_gen].to(device)
            G_condition = G_condition.view(-1, 7, 1)

            ### condition_gen(ramdom condition(y))을 D에 들어갈 수 있는 shape으로 변형-> shape(batch_size,클래스 갯수,10240)
            D_condition = fill[condition_gen].to(device)

            ##2-3 train netD -------------------------------------------------------------------------------------------
            netD.zero_grad()

            output = netD(real_signal, real_signal_condition).view(-1)
            errD_real = criterion(output, real_label)
            D_x = output.mean().item()  # D_x -> D(x)

            fake_signal = netG(z, G_condition)
            output = netD(fake_signal.detach(), D_condition).view(-1)
            errD_fake = criterion(output, fake_label)
            D_G_z = output.mean().item()  # D_G_z1 = D(G(Z))의 output

            errD = (errD_real + errD_fake) / 2  # 일반 dcgan
            errD.backward()

            optimizerD.step()

            ##2-4 train netG -------------------------------------------------------------------------------------------
            netG.zero_grad()

            output = netD(fake_signal, D_condition).view(-1)
            # loss log(D(G(z)))
            errG = criterion(output, real_label)
            # save values for plots
            errG.backward()
            optimizerG.step()

        loss_D.append(round(errD.item(),2))
        loss_G.append(round(errG.item(),2))
        D_X.append(round(D_x,2))
        D_G_Z.append(round(D_G_z,2))

        if D_x >=0.5 and D_G_z >=0.5 :
            index.append(epoch)

        print('[%d/%d]\tLoss_D: %.3f\tLoss_G: %.3f\tD(x): %.3f\tD(G(z)): %.3f'
              % (epoch, epochs, errD.item(), errG.item(), D_x, D_G_z))

        '#3 Save generator model---------------------------------------------------------------------------------------'
        if D_x >= 0.5 and D_G_z >= 0.5:
            # torch.save(netG.state_dict(), 'C:/Users/com/Desktop/pytorch/GAN/models/ONEGAN/10240/WOD/dcgan_netG_{}.pth'.format(epoch))
            os.chdir('C:/Users/com/Desktop/pytorch/model/save/strong_imbalance/GAN/C_GAN/10240')
            PATH = os.getcwd()
            model_name = 'cGAN_netG_{}.pth'.format(epoch)
            save_model_path = os.path.join(PATH, model_name)
            torch.save(netG.state_dict(), save_model_path)
            # torch.save(netD.state_dict(), '/GAN/models/ONEGAN/dcgan_netD_{}.pth'.format(epoch))


        '#4 Save generated img ---------------------------------------------------------------------------------------'
        if D_x >= 0.5 and D_G_z >= 0.5:
            with torch.no_grad():
                fake_signal = netG(z,G_condition).detach().cpu()
                f, a = plt.subplots(2, 2, figsize=(5, 5))
                for i in range(2):
                    for j in range(2):
                        a[i][j].plot(fake_signal[i * 2 + j].view(-1))
                        a[i][j].set_xticks(())
                        a[i][j].set_yticks(())

                plt.ioff()
                # plt.savefig('C:/Users/com/Desktop/pytorch/GAN/image/1D/10240/WOD/epoch_%d.png' % epoch,dpi=100)

                os.chdir('C:/Users/com/Desktop/pytorch/image/GAN/C_GAN')
                PATH = os.getcwd()
                img_name = 'epoch_{}.png'.format(epoch)
                save_img_path = os.path.join(PATH, img_name)
                plt.savefig(save_img_path, dpi=100)
                # plt.savefig('C:/Users/com/Desktop/pytorch/GAN/image/1D/10240/WOD/epoch_{}.png' .format(epoch), dpi=100)
                plt.close()

    '#5 GAN loss 및 index 저장-------------------------------------------------------------------------------------------'
    loss = [loss_D, loss_G, D_X, D_G_Z]

    with open("C:/Users/com/Desktop/pytorch/gan_loss_csv/loss.csv", 'w') as file:
        writer = csv.writer(file)
        writer.writerow(loss)

    with open("C:/Users/com/Desktop/pytorch/gan_loss_csv/index.csv", 'w') as file:
        writer = csv.writer(file)
        writer.writerow(index)

    print('finish')
    return index

#G가 만들어낸 csv파일 save
def Save_csv(sample_num,condition,signal_type,model_name):
    start_time = time.time()

    # G의 input이 될 condition variable(labels) 생성기 - size(6,6)
    onehot = torch.zeros(7, 7).scatter_(1, torch.tensor([0, 1, 2, 3, 4, 5, 6]).view(7, 1), 1)  # scatter_()

    # latent variable(z)
    z = torch.randn(sample_num, 100, 1, device=device)

    # random condition(y)
    condition_gen = (np.full(sample_num,1) * condition).squeeze()   # signal type label 순서= SB(1),SI(2),SOD(3),WB(4),WI(5),WOD(6)
    condition_gen = torch.Tensor(condition_gen).type(torch.LongTensor)

    # condition_gen(ramdom condition(y))을 G에 들어갈 수 있는 shape으로 변형
    G_y = onehot[condition_gen].to(device)
    G_y = G_y.view(-1, 7, 1)

    # 모델 불러오기
    model_G = Generator2().to(device)

    os.chdir('C:/Users/com/Desktop/pytorch/model/save/strong_imbalance/GAN/C_GAN/10240')
    PATH = os.getcwd()
    load_path = os.path.join(PATH,model_name)

    model_state_dict = torch.load(load_path, map_location=device)
    model_G.load_state_dict(model_state_dict)

    # 불러온 모델 사용하여 signal 생성하고 csv로 저장 ------------------------------------------------------------------------
    with torch.no_grad():
        model_G.eval()
        save_signal = model_G(z,G_y).detach().cpu()

    save_signal=save_signal.numpy().squeeze()

    for i in range(len(save_signal[:,0])):
        df = pd.DataFrame(save_signal[i])

        os.chdir('C:/Users/com/Desktop/pytorch/generated_csv/C_GAN')
        PATH = os.getcwd()
        csv_name = 'CGAN_signal_4_{}.csv'.format(i)
        save_csv_path = os.path.join(PATH,signal_type,csv_name)

        df.to_csv(save_csv_path, index=False)
        # df.to_csv('C:/Users/com/Desktop/pytorch/GAN/generative_csv/10240/WOD/gan_signal_{}.csv'.format(i), index=False)

    test_time = time.time() - start_time
    print('총 실험 소요된 시간 ... : {:.2f}'.format(test_time))

    print(signal_type,'finish')






























