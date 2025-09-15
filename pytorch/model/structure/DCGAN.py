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
from sklearn.preprocessing import MinMaxScaler
import imageio
import pickle
import load.Data_load as load
from torchsummary import summary
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
scaler = MinMaxScaler() # 0~1 정규화

def weights_init(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find('BatchNorm') != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)

'## 1D Structure(Batch_size,channel_size, lengh)-------------------------------------------------------------------------------------------------'

#size 2560
class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.main = nn.Sequential(
            #input 1->106
            nn.ConvTranspose1d(100, 256, 106, 1, 0, bias=False),
            # nn.BatchNorm1d(256),
            # nn.ReLU(True),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.5),

            # input 106->213
            nn.ConvTranspose1d(256, 128, 5, 2, 1, bias=False),
            # nn.BatchNorm1d(128),
            # nn.ReLU(True),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.5),

            # input 213->426
            nn.ConvTranspose1d(128, 64, 4, 2, 1, bias=False),
            # nn.BatchNorm1d(64),
            # nn.ReLU(True),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.5),

            # input 426->852
            nn.ConvTranspose1d(64, 32, 4, 2, 1,1, bias=False),
            # nn.BatchNorm1d(32),
            # nn.ReLU(True),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.5),

            # input 852->2560
            nn.ConvTranspose1d(32, 1, 6, 3, 1,0, bias=False),
            nn.Tanh())

    def forward(self, x):
        x = self.main(x)
        return x
class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.main = nn.Sequential(
            # input 2560
            nn.Conv1d(1, 32, kernel_size=6, stride=3, padding=0, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.5),

            # state size 852
            nn.Conv1d(32, 64, kernel_size=4, stride=2, padding=1, bias=False),
            # nn.BatchNorm1d(64),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.5),

            # state size 426
            nn.Conv1d(64, 128, kernel_size=4,stride=2, padding=1, bias=False),
            # nn.BatchNorm1d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.5),

            # state size 213
            nn.Conv1d(128, 256, kernel_size=4,stride=2, padding=1, bias=False),
            # nn.BatchNorm1d(256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.5),

            # state size 106
            nn.Conv1d(256, 1, kernel_size=106, stride=1, padding=0, bias=False),
            nn.Sigmoid())

    def forward(self, x, y=None):
        x = self.main(x)
        return x

#size 5120
class Generator2(nn.Module):
    def __init__(self):
        super().__init__()
        self.main = nn.Sequential(
            #input 1->106
            nn.ConvTranspose1d(100, 256, 106, 1, 0, bias=False),
            # nn.BatchNorm1d(256),
            # nn.ReLU(True),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.5),

            # input 106->213
            nn.ConvTranspose1d(256, 128, 4, 2, 1, bias=False),
            # nn.BatchNorm1d(128),
            # nn.ReLU(True),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.5),

            # input 213->426
            nn.ConvTranspose1d(128, 64, 4, 2, 1, bias=False),
            # nn.BatchNorm1d(64),
            # nn.ReLU(True),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.5),

            # input 426->852
            nn.ConvTranspose1d(64, 32, 4, 2, 1,0, bias=False),
            # nn.BatchNorm1d(32),
            # nn.ReLU(True),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.5),

            # input 852->1706
            nn.ConvTranspose1d(32, 16, 4, 2, 0, 0, bias=False),
            # nn.BatchNorm1d(32),
            # nn.ReLU(True),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.5),

            # input 1706->5120
            nn.ConvTranspose1d(16, 1, 6, 3, 1,1, bias=False),
            nn.Tanh())

    def forward(self, x):
        x = self.main(x)
        return x
class Discriminator2(nn.Module):
    def __init__(self):
        super().__init__()
        self.main = nn.Sequential(
            # size 5120
            nn.Conv1d(1, 16, kernel_size=6, stride=3, padding=0, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.5),

            # state size 1705
            nn.Conv1d(16, 32, kernel_size=4, stride=2, padding=1, bias=False),
            # nn.BatchNorm1d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.5),

            # state size 852
            nn.Conv1d(32, 64, kernel_size=4, stride=2, padding=1, bias=False),
            # nn.BatchNorm1d(64),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.5),

            # state size 426
            nn.Conv1d(64, 128, kernel_size=4,stride=2, padding=1, bias=False),
            # nn.BatchNorm1d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.5),

            # state size 213
            nn.Conv1d(128, 256, kernel_size=4,stride=2, padding=1, bias=False),
            # nn.BatchNorm1d(256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.5),

            # state size 106
            nn.Conv1d(256, 1, kernel_size=106, stride=1, padding=0, bias=False),
            nn.Sigmoid())

    def forward(self, x, y=None):
        x = self.main(x)
        return x

#size 10240
class Generator3(nn.Module):
    def __init__(self):
        super().__init__()
        self.main = nn.Sequential(
            #input 1->128
            nn.ConvTranspose1d(in_channels=100, out_channels=128, kernel_size=128, stride=1, padding=0, bias=False),
            # nn.BatchNorm1d(128),
            # nn.ReLU(True),
            nn.LeakyReLU(0.2),
            # nn.Dropout(0.5),

            # input 128->256
            nn.ConvTranspose1d(128, 64, 4, 2, 1, bias=False),
            # nn.BatchNorm1d(64),
            # nn.ReLU(True),
            nn.LeakyReLU(0.2),
            # nn.Dropout(0.5),

            # input 256->512
            nn.ConvTranspose1d(64, 32, 4, 2, 1, bias=False),
            # nn.BatchNorm1d(32),
            # nn.ReLU(True),
            nn.LeakyReLU(0.2),
            # nn.Dropout(0.5),

            # input 512->2048
            nn.ConvTranspose1d(32, 16, 6, 4, 1,0, bias=False),
            # nn.BatchNorm1d(16),
            # nn.ReLU(True),
            nn.LeakyReLU(0.2),
            # nn.Dropout(0.5),

            # input 2048->10240
            nn.ConvTranspose1d(16, 1, 7, 5, 1,0, bias=False),
            nn.Tanh())

    def forward(self, x):
        x = self.main(x)
        return x
class Discriminator3(nn.Module):
    def __init__(self):
        super().__init__()
        self.main = nn.Sequential(
            # size 10240 -> 2048
            nn.Conv1d(in_channels=1, out_channels=16, kernel_size=7, stride=5, padding=1, bias=False),
            # nn.BatchNorm1d(16),
            nn.LeakyReLU(0.2, inplace=True),
            # nn.Dropout(0.5),

            # size 2048 -> 512
            nn.Conv1d(16, 32, kernel_size=6, stride=4, padding=1, bias=False),
            # nn.BatchNorm1d(32),
            nn.LeakyReLU(0.2, inplace=True),
            # nn.Dropout(0.5),

            # size 512 -> 256
            nn.Conv1d(32, 64, kernel_size=4, stride=2, padding=1, bias=False),
            # nn.BatchNorm1d(64),
            nn.LeakyReLU(0.2, inplace=True),
            # nn.Dropout(0.5),

            # size 256 -> 128
            nn.Conv1d(64, 128, kernel_size=4,stride=2, padding=1, bias=False),
            # nn.BatchNorm1d(128),
            nn.LeakyReLU(0.2, inplace=True),
            # nn.Dropout(0.5),

            # size 128-> 1
            nn.Conv1d(128, 1, kernel_size=128, stride=1, padding=0, bias=False),
            nn.Sigmoid())

    def forward(self, x, y=None):
        x = self.main(x)
        return x


#size 10240 -lsgan
class Generator4(nn.Module):
    def __init__(self):
        super(Generator4,self).__init__()
        self.conv = nn.Sequential(
            #input 1->128
            nn.ConvTranspose1d(in_channels=100, out_channels=128, kernel_size=128, stride=1, padding=0, bias=False),
            # nn.BatchNorm1d(128),
            nn.ReLU(True),
            # nn.LeakyReLU(0.2),
            # nn.Dropout(0.5),

            # input 128->256
            nn.ConvTranspose1d(128, 64, 4, 2, 1, bias=False),
            # nn.BatchNorm1d(128),
            nn.ReLU(True),
            # nn.LeakyReLU(0.2),
            # nn.Dropout(0.5),

            # input 256->512
            nn.ConvTranspose1d(64, 32, 4, 2, 1, bias=False),
            # nn.BatchNorm1d(64),
            nn.ReLU(True),
            # nn.LeakyReLU(0.2),
            # nn.Dropout(0.5),

            # input 512->2048
            nn.ConvTranspose1d(32, 16, 6, 4, 1,0, bias=False),
            # nn.BatchNorm1d(32),
            nn.ReLU(True),
            # nn.LeakyReLU(0.2),
            # nn.Dropout(0.5),

            # input 2048->10240
            nn.ConvTranspose1d(16, 1, 7, 5, 1,0, bias=False),
            nn.Tanh())

    def forward(self, x):
        x=x.view(-1,100,1)
        x = self.conv(x)
        return x
class Discriminator4(nn.Module):
    def __init__(self):
        super(Discriminator4,self).__init__()
        self.conv = nn.Sequential(
            # size 10240 -> 2048
            nn.Conv1d(1, 16, kernel_size=7, stride=5, padding=1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            # nn.Dropout(0.5),

            # size 2048 -> 512
            nn.Conv1d(16, 32, kernel_size=6, stride=4, padding=1, bias=False),
            # nn.BatchNorm1d(128),
            nn.LeakyReLU(0.2, inplace=True),
            # nn.Dropout(0.5),

            # size 512 -> 256
            nn.Conv1d(32, 64, kernel_size=4, stride=2, padding=1, bias=False),
            # nn.BatchNorm1d(64),
            nn.LeakyReLU(0.2, inplace=True),
            # nn.Dropout(0.5),

            # size 256 -> 128
            nn.Conv1d(64, 128, kernel_size=4,stride=2, padding=1, bias=False),
            # nn.BatchNorm1d(128),
            nn.LeakyReLU(0.2, inplace=True),
            # nn.Dropout(0.5),

            # size 128-> 1
            nn.Conv1d(128, 1, kernel_size=128, stride=1, padding=0, bias=False))

    def forward(self, x):
        x = self.conv(x)
        return x.view(-1,1)

# 모델 구조 확인
# G = Generator3().to(device)
# D = Discriminator3().to(device)
#
# summary(G, input_size=(100,1))
# summary(D, input_size=(1,10240))
#

'## Save(model,img,csv)-------------------------------------------------------------------------------------------------'

#data load -> gan train -> model 및 img 저장
def Save_model_img(signal_type,sample_num,sample_len,Batch_size,epochs,seed):

    '##1 Signal(data) load --------------------------------------------------------------------------------------------------'

    os.chdir('D:/Data/signal_data/csv/normalization/10240')
    PATH = os.getcwd()
    load_path = os.path.join(PATH,signal_type)

    Signal_Data = np.array(load.Folder_data_Read(load_path,sample_num,seed)).astype('float32')
    np.random.shuffle(Signal_Data)
    Signal_Data = Signal_Data[:,:,:1].squeeze(-1).reshape(-1,sample_len)
    Signal_Data = Signal_Data.reshape(Signal_Data.shape[0], 1, sample_len)
    Signal_Data = Signal_Data[:int((len(Signal_Data) / 10) * 7)]
    trainloader = DataLoader(Signal_Data, batch_size=Batch_size, shuffle=True)

    '##2 Action setting -----------------------------------------------------------------------------------------------'

    # init netD and netG
    netG = Generator3().to(device)
    netD = Discriminator3().to(device)

    # optimizerD = optim.Adam(netD.parameters(), lr=1e-4)
    # optimizerG = optim.Adam(netG.parameters(), lr=1e-4)
    optimizerD = optim.Adam(netD.parameters(), lr=1e-4, betas=(0.5, 0.999))
    optimizerG = optim.Adam(netG.parameters(), lr=1e-4, betas=(0.5, 0.999))

    criterion = nn.BCELoss()
    # criterion2 = nn.MSELoss()

    # latent variable(vector) z
    fixed_noise = torch.randn(Batch_size, 100, 1, device=device)


    '##3 Train GAN -----------------------------------------------------------------------------------------------------'
    for epoch in range(epochs):
        for step, data in enumerate(trainloader):

            real_signal = data.to(device)
            batch_size = real_signal.size(0)

            real_label = torch.full((batch_size,), 1., dtype=torch.float, device=device)
            fake_label = torch.full((batch_size,), 0., dtype=torch.float, device=device)


            ### train netG ####-------------------
            netG.zero_grad()

            #latent variable(z)
            z = torch.randn(batch_size, 100, 1, device=device)
            fake = netG(z)

            # label.fill_(1.)   #real_label = 1.
            output = netD(fake).view(-1)
            errG = criterion(output, real_label) #일반 dcgan
            # errG = criterion2(output, label)*0.5  #lsgan
            errG.backward()
            optimizerG.step()

            ### train netD ###-------------
            netD.zero_grad()

            output = netD(real_signal).view(-1)
            errD_real = criterion(output, real_label)  #일반 dcgan
            # errD_real = criterion2(output, label) # lsgan
            D_x = output.mean().item() #D_x -> D(x)

            # label.fill_(0.)       # fake_label = 0.
            output = netD(fake.detach()).view(-1)
            errD_fake = criterion(output, fake_label)  #일반 dcgan
            # errD_fake = criterion2(output, label)   #lsgan
            D_G_z = output.mean().item()  #D_G_z1 = D(G(Z))의 output

            errD = (errD_real + errD_fake)/2 #일반 dcgan
            # errD = (errD_real + errD_fake)*0.5 #lsgan
            errD.backward()

            optimizerD.step()

        # if epoch % 2 ==0 :
        print('[%d/%d]\tLoss_D: %.3f\tLoss_G: %.3f\tD(x): %.3f\tD(G(z)): %.3f'
                 % (epoch, epochs, errD.item(), errG.item(), D_x, D_G_z))

        '##4 Save Generator model --------------------------------------------------------------------------------------'

        # torch.save(netG.state_dict(), 'C:/Users/com/Desktop/pytorch/GAN/models/ONEGAN/10240/WOD/dcgan_netG_{}.pth'.format(epoch))
        os.chdir('C:/Users/com/Desktop/pytorch/model/save/medium_imbalance/GAN/DCGAN/10240')
        PATH = os.getcwd()
        model_name = 'dcgan_netG_{}.pth'.format(epoch)
        save_model_path = os.path.join(PATH,signal_type,model_name)
        torch.save(netG.state_dict(),save_model_path)
        # torch.save(netD.state_dict(), '/GAN/models/ONEGAN/dcgan_netD_{}.pth'.format(epoch))


        '##5 Save generated img(made by G) ---------------------------------------------------------------------------------------'
        with torch.no_grad():
            fake_signal = netG(fixed_noise).detach().cpu()
            f, a = plt.subplots(2, 2, figsize=(5, 5))
            for i in range(2):
                for j in range(2):
                    a[i][j].plot(fake_signal[i * 2 + j].view(-1))
                    a[i][j].set_xticks(())
                    a[i][j].set_yticks(())

            plt.ioff()
            # plt.savefig('C:/Users/com/Desktop/pytorch/GAN/image/1D/10240/WOD/epoch_%d.png' % epoch,dpi=100)

            os.chdir('C:/Users/com/Desktop/pytorch/image/GAN/DCGAN')
            PATH = os.getcwd()
            img_name = 'epoch_{}.png'.format(epoch)
            save_img_path = os.path.join(PATH,signal_type,img_name)
            plt.savefig(save_img_path,dpi=100)
            # plt.savefig('C:/Users/com/Desktop/pytorch/GAN/image/1D/10240/WOD/epoch_{}.png' .format(epoch), dpi=100)
            plt.close()

    print('{} finish'.format(signal_type))

def Train_plot(signal_type,sample_num,sample_len,Batch_size,epochs,seed):

    '##1 Signal(data) load ---------------------------------------------------------------------------------------------'

    os.chdir('D:/Data/signal_data/csv/normalization/10240')
    PATH = os.getcwd()
    load_path = os.path.join(PATH,signal_type)

    Signal_Data = np.array(load.Folder_data_Read(load_path,sample_num,seed)).astype('float32')
    np.random.shuffle(Signal_Data)
    Signal_Data = Signal_Data[:,:,:1].squeeze(-1).reshape(-1,sample_len)
    Signal_Data = Signal_Data.reshape(Signal_Data.shape[0], 1, sample_len)
    Signal_Data = Signal_Data[:int((len(Signal_Data) / 10) * 7)]
    trainloader = DataLoader(Signal_Data, batch_size=Batch_size, shuffle=True)

    '##2 Action setting -----------------------------------------------------------------------------------------------'

    # init netD and netG
    netG = Generator3().to(device)
    netD = Discriminator3().to(device)

    # optimizerD = optim.Adam(netD.parameters(), lr=1e-4)
    # optimizerG = optim.Adam(netG.parameters(), lr=1e-4)
    optimizerD = optim.Adam(netD.parameters(), lr=1e-4, betas=(0.5, 0.999))
    optimizerG = optim.Adam(netG.parameters(), lr=1e-4, betas=(0.5, 0.999))

    criterion = nn.BCELoss()
    # criterion2 = nn.MSELoss()

    # latent variable(vector) z
    fixed_noise = torch.randn(Batch_size, 100, 1, device=device)


    '##3 Train GAN -----------------------------------------------------------------------------------------------------'
    for epoch in range(epochs):
        for step, data in enumerate(trainloader):

            real_signal = data.to(device)
            batch_size = real_signal.size(0)

            real_label = torch.full((batch_size,), 1., dtype=torch.float, device=device)
            fake_label = torch.full((batch_size,), 0., dtype=torch.float, device=device)

            ### train netG ####-------------------
            netG.zero_grad()

            #latent variable(z)
            z = torch.randn(batch_size, 100, 1, device=device)
            fake = netG(z)

            # label.fill_(1.)   #real_label = 1.
            output = netD(fake).view(-1)
            errG = criterion(output, real_label) #일반 dcgan
            # errG = criterion2(output, label)*0.5  #lsgan
            errG.backward()
            optimizerG.step()

            ### train netD ###-------------
            netD.zero_grad()

            output = netD(real_signal).view(-1)
            errD_real = criterion(output, real_label)  #일반 dcgan
            # errD_real = criterion2(output, label) # lsgan
            D_x = output.mean().item() #D_x -> D(x)

            # label.fill_(0.)       # fake_label = 0.
            output = netD(fake.detach()).view(-1)
            errD_fake = criterion(output, fake_label)  #일반 dcgan
            # errD_fake = criterion2(output, label)   #lsgan
            D_G_z = output.mean().item()  #D_G_z1 = D(G(Z))의 output

            errD = (errD_real + errD_fake)/2 #일반 dcgan
            # errD = (errD_real + errD_fake)*0.5 #lsgan
            errD.backward()

            optimizerD.step()

        # if epoch % 2 ==0 :
        print('[%d/%d]\tLoss_D: %.3f\tLoss_G: %.3f\tD(x): %.3f\tD(G(z)): %.3f'
                 % (epoch, epochs, errD.item(), errG.item(), D_x, D_G_z))

        '##4 Save Generator model --------------------------------------------------------------------------------------'

        # torch.save(netG.state_dict(), 'C:/Users/com/Desktop/pytorch/GAN/models/ONEGAN/10240/WOD/dcgan_netG_{}.pth'.format(epoch))
        os.chdir('C:/Users/com/Desktop/pytorch/model/save/medium_imbalance/GAN/DCGAN/10240')
        PATH = os.getcwd()
        model_name = 'dcgan_netG_{}.pth'.format(epoch)
        save_model_path = os.path.join(PATH,signal_type,model_name)

        torch.save(netG.state_dict(),save_model_path)
        # torch.save(netD.state_dict(), '/GAN/models/ONEGAN/dcgan_netD_{}.pth'.format(epoch))

        '##5 Save generated img(made by G) ---------------------------------------------------------------------------------------'
        with torch.no_grad():
            fake_signal = netG(fixed_noise).detach().cpu()
            f, a = plt.subplots(2, 2, figsize=(5, 5))
            for i in range(2):
                for j in range(2):
                    a[i][j].plot(fake_signal[i * 2 + j].view(-1))
                    a[i][j].set_xticks(())
                    a[i][j].set_yticks(())

            plt.ioff()
            # plt.savefig('C:/Users/com/Desktop/pytorch/GAN/image/1D/10240/WOD/epoch_%d.png' % epoch,dpi=100)

            os.chdir('C:/Users/com/Desktop/pytorch/image/GAN/DCGAN')
            PATH = os.getcwd()
            img_name = 'epoch_{}.png'.format(epoch)
            save_img_path = os.path.join(PATH,signal_type,img_name)
            plt.savefig(save_img_path,dpi=100)
            # plt.savefig('C:/Users/com/Desktop/pytorch/GAN/image/1D/10240/WOD/epoch_{}.png' .format(epoch), dpi=100)
            plt.close()

    print('{} finish'.format(signal_type))
    return fake_signal


#G가 만들어낸 csv파일 save
def Save_csv(sample_num,signal_type,model_type):
    save_fixed_noise = torch.randn(sample_num, 100, 1, device=device)

    model_G = Generator3().to(device)
    model_D = Discriminator3().to(device)

    # 모델 불러오기 -----------------------
    os.chdir('C:/Users/com/Desktop/pytorch/model/save/medium_imbalance/GAN/DCGAN/10240')
    PATH = os.getcwd()
    load_path = os.path.join(PATH,signal_type,model_type)

    model_state_dict = torch.load(load_path, map_location=device)
    # model_state_dict = torch.load('C:/Users/com/Desktop/pytorch/GAN/models/ONEGAN/10240/WOD/dcgan_netG_14.pth', map_location=device)
    model_G.load_state_dict(model_state_dict)

    # 불러온 모델 사용 --------------------
    with torch.no_grad():
        model_G.eval()
        save_signal = model_G(save_fixed_noise).detach().cpu() #generated signal(made by G)

    save_signal=save_signal.numpy().squeeze()

    for i in range(len(save_signal[:,0])):
        df = pd.DataFrame(save_signal[i])

        os.chdir('C:/Users/com/Desktop/pytorch/generated_csv/DCGAN')
        PATH = os.getcwd()
        csv_name = 'DCGAN_signal_{}.csv'.format(i)
        save_csv_path = os.path.join(PATH,signal_type,csv_name)

        df.to_csv(save_csv_path, index=False)
        # df.to_csv('C:/Users/com/Desktop/pytorch/GAN/generative_csv/10240/WOD/gan_signal_{}.csv'.format(i), index=False)

    print('{} finish'.format(signal_type))

def Generate_data(sample_num,signal_type,model_type):
    Generated_fixed_noise = torch.randn(sample_num, 100, 1, device=device)

    model_G = Generator3().to(device)
    model_D = Discriminator3().to(device)

    # 모델 불러오기 -----------------------
    os.chdir('C:/Users/com/Desktop/pytorch/model/save/medium_imbalance/GAN/DCGAN/10240')
    PATH = os.getcwd()
    load_path = os.path.join(PATH,signal_type,model_type)

    model_state_dict = torch.load(load_path, map_location=device)
    # model_state_dict = torch.load('C:/Users/com/Desktop/pytorch/GAN/models/ONEGAN/10240/WOD/dcgan_netG_14.pth', map_location=device)
    model_G.load_state_dict(model_state_dict)

    # 불러온 모델 사용하는 data generate -----------------------------------
    with torch.no_grad():
        model_G.eval()
        G_signal = model_G(Generated_fixed_noise).detach().cpu() #generated signal(made by G)

    G_signal=G_signal.numpy().squeeze()

    return G_signal





