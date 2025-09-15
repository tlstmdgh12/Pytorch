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
torch.cuda.empty_cache() #gpu 캐시 데이터 삭제 - gpu out-of-memory 해결
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# 2560
class Encoder(nn.Module):
    def __init__(self):
        super(Encoder, self).__init__()
        # convolutional filters, work excellent with image data
        self.features = nn.Sequential(
            # # size 5120->2560
            # nn.Conv2d(1, 16, (4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            # nn.LeakyReLU(0.2, inplace=True),
            # # nn.ReLU(True),
            # # nn.Dropout(0.3),

            #size 2560->640
            nn.Conv2d(1,16,(4,1),stride=(2,1),padding=(1,0), bias=False),
            nn.BatchNorm2d(16),
            nn.LeakyReLU(0.2, inplace=True),
            # nn.ReLU(True),
            # nn.Dropout(0.3),
            nn.MaxPool2d(1, 2),

            #size 640->160
            nn.Conv2d(16, 32, (4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True),
            # nn.ReLU(True),
            # nn.Dropout(0.3),
            nn.MaxPool2d(1, 2),

            # size 160 -> 40
            nn.Conv2d(32, 64,(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            # nn.ReLU(True),
            # nn.Dropout(0.3),
            nn.MaxPool2d(1, 2),

            # size 40 -> 10
            nn.Conv2d(64, 128, (4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            # nn.ReLU(True),
            # nn.Dropout(0.3),
            nn.MaxPool2d(1, 2))

        # final layer is fully connected
        self.classifier = nn.Sequential(
            nn.Linear(10 * 128, 10))

    def forward(self, x):
         x = self.features(x)
         x = x.view(-1, 10 * 128)
         x = self.classifier(x)

         return x
class Decoder(nn.Module):
    def __init__(self):
        super(Decoder, self).__init__()

        self.fc = nn.Sequential(
            nn.Linear(10, 128 * 10 * 1),
            nn.ReLU())

        # deconvolutional filters, essentially inverse of convolutional filters
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(128, 64, (8, 1), stride=(4, 1), padding=(2, 0), bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            # nn.LeakyReLU(0.2, inplace=True),
            # nn.Dropout(0.3),

            nn.ConvTranspose2d(64, 32, (8, 1), stride=(4, 1), padding=(2, 0), bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(True),
            # nn.LeakyReLU(0.2, inplace=True),
            # nn.Dropout(0.3),

            nn.ConvTranspose2d(32, 16, (8, 1), stride=(4, 1), padding=(2, 0), bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(True),
            # nn.LeakyReLU(0.2, inplace=True),
            # nn.Dropout(0.3),

            nn.ConvTranspose2d(16, 1, (8, 1), stride=(4, 1), padding=(2, 0), bias=False),
            # nn.Sigmoid())
            nn.Tanh())
            # nn.ConvTranspose2d(16, 1, (8, 1), stride=(4, 1), padding=(2, 0), bias=False),
            # # nn.Sigmoid())
            # nn.Tanh())

    def forward(self, x):
        # print('dec')
        # print('input ',x.size())
        x = self.fc(x)
        x = x.view(-1, 128, 10, 1)
        x = self.deconv(x)
        return x

# 5120
class Encoder2(nn.Module):
    def __init__(self):
        super(Encoder2, self).__init__()
        # convolutional filters, work excellent with image data
        self.features = nn.Sequential(
            # size 5120->2560
            nn.Conv2d(1, 16, (4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            # nn.BatchNorm2d(16),
            nn.LeakyReLU(0.2, inplace=True),
            # # nn.ReLU(True),
            # nn.Dropout(0.3),

            #size 2560->640
            nn.Conv2d(16,32,(4,1),stride=(2,1),padding=(1,0), bias=False),
            # nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True),
            # nn.ReLU(True),
            # nn.Dropout(0.3),
            nn.MaxPool2d(1, 2),

            #size 640->160
            nn.Conv2d(32, 64, (4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            # nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            # nn.ReLU(True),
            # nn.Dropout(0.3),
            nn.MaxPool2d(1, 2),

            # size 160 -> 40
            nn.Conv2d(64, 64,(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            # nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            # nn.ReLU(True),
            # nn.Dropout(0.3),
            nn.MaxPool2d(1, 2))

        # final layer is fully connected
        self.classifier = nn.Sequential(
            nn.Linear(40 * 64, 20))

    def forward(self, x):
         x = self.features(x)
         x = x.view(-1, 40 * 64)
         x = self.classifier(x)

         return x
class Decoder2(nn.Module):
    def __init__(self):
        super(Decoder2, self).__init__()

        self.fc = nn.Sequential(
            nn.Linear(20, 64 * 40 * 1),
            nn.ReLU())

        # deconvolutional filters, essentially inverse of convolutional filters
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(64, 64, (4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            # nn.BatchNorm2d(64),
            nn.ReLU(),
            # nn.LeakyReLU(0.2, inplace=True),
            # nn.Dropout(0.3),

            nn.ConvTranspose2d(64, 32, (8, 1), stride=(4, 1), padding=(2, 0), bias=False),
            # nn.BatchNorm2d(32),
            nn.ReLU(),
            # nn.LeakyReLU(0.2, inplace=True),
            # nn.Dropout(0.3),

            nn.ConvTranspose2d(32, 16, (8, 1), stride=(4, 1), padding=(2, 0), bias=False),
            # nn.BatchNorm2d(16),
            nn.ReLU(),
            # nn.Dropout(0.3),

            nn.ConvTranspose2d(16, 1, (8, 1), stride=(4, 1), padding=(2, 0), bias=False),
            # nn.Sigmoid())
            nn.Tanh())

    def forward(self, x):
        # print('dec')
        # print('input ',x.size())
        x = self.fc(x)
        x = x.view(-1, 64, 40, 1)
        x = self.deconv(x)
        return x

# 10240 - 최종적으로 실험결과에 쓰인 모델
class Encoder3(nn.Module):
    def __init__(self):
        super(Encoder3, self).__init__()

        self.features = nn.Sequential(

            # size 10240->2560
            nn.Conv2d(in_channels=1, out_channels=64, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            # nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            # nn.Tanh(),
            # nn.ReLU(True),
            # nn.Dropout(0.3),
            nn.MaxPool2d(1, 2),

            #size 2560->640
            nn.Conv2d(64,128,kernel_size=(4,1),stride=(2,1),padding=(1,0), bias=False),
            # nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            # nn.Tanh(),
            # nn.ReLU(True),
            # nn.Dropout(0.3),
            nn.MaxPool2d(1, 2),

            #size 640->160
            nn.Conv2d(128, 256, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            # nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            # nn.Tanh(),
            # nn.ReLU(True),
            # nn.Dropout(0.3),
            nn.MaxPool2d(1, 2),

            # size 160 -> 40
            nn.Conv2d(256, 512, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            # nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True),
            # nn.Tanh(),
            # nn.ReLU(True),
            # nn.Dropout(0.3),
            nn.MaxPool2d(1, 2))

        # final layer is fully connected
        self.flatten = nn.Sequential(
            nn.Linear(40 * 512, 100))

    def forward(self, x):
         x = self.features(x)
         x = x.view(-1, 40 * 512)
         x = self.flatten(x)

         return x
class Decoder3(nn.Module):
    def __init__(self):
        super(Decoder3, self).__init__()

        self.fc = nn.Sequential(
            nn.Linear(100, 512 * 40 * 1),
            nn.ReLU())

        # deconvolutional filters, essentially inverse of convolutional filters
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(in_channels=512, out_channels=256, kernel_size=(8, 1), stride=(4, 1), padding=(2, 0), bias=False),
            # nn.BatchNorm2d(256),
            nn.ReLU(True),
            # nn.LeakyReLU(0.2, inplace=True),
            # nn.Dropout(0.3),

            nn.ConvTranspose2d(256, 128, kernel_size=(8, 1), stride=(4, 1), padding=(2, 0), bias=False),
            # nn.BatchNorm2d(128),
            nn.ReLU(True),
            # nn.LeakyReLU(0.2, inplace=True),
            # nn.Dropout(0.3),

            nn.ConvTranspose2d(128, 64, kernel_size=(8, 1), stride=(4, 1), padding=(2, 0), bias=False),
            # nn.BatchNorm2d(64),
            nn.ReLU(True),
            # nn.LeakyReLU(0.2, inplace=True),
            # nn.Dropout(0.3),

            nn.ConvTranspose2d(64, 1, kernel_size=(8, 1), stride=(4, 1), padding=(2, 0), bias=False),
            # nn.Sigmoid())
            nn.Tanh())

    def forward(self, x):
        # print('dec')
        # print('input ',x.size())
        x = self.fc(x)
        x = x.view(-1, 512, 40, 1)
        x = self.deconv(x)
        return x



# Suffled recon loss = [suffle 된 것 <-> suffle 된 것의 recon  ex - b7, b4, b9 <-> b7 hat, b4 hat, b9 hat]
def Train_save(encoder,decoder,learing_rate,epochs,batch_size,train_x,train_y,train_loader):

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

            # 2-1  : 0~6(정상과 이상 모두 포함)까지의 label 중 한개 랜덤 선택
            random_label = np.random.choice(7, 1)
            x_choice = train_x[train_y == random_label]
            y_choice = train_y[train_y == random_label]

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

# Train 및 Train 된 latent 저장
def Train_plot_save(encoder,decoder,learing_rate,epochs,batch_size,train_x,train_y,train_loader,save_loss):

    criterion = nn.MSELoss()
    criterion = criterion.to(device)

    enc_optim = torch.optim.Adam(encoder.parameters(), lr=learing_rate)
    dec_optim = torch.optim.Adam(decoder.parameters(), lr=learing_rate)

    # enc_optim = torch.optim.Adam(encoder.parameters(), lr=learing_rate, betas=(0.5, 0.999))
    # dec_optim = torch.optim.Adam(decoder.parameters(), lr=learing_rate, betas=(0.5, 0.999))

    for epoch in range(epochs):
        sum_loss = 0.0
        mse_loss = 0.0
        mse2_loss = 0.0  # discr -> discriminator

        # train for one epoch -- set nets to train mode
        encoder.train()
        decoder.train()

        #latent 저장용 리스트
        if epoch % 5 == 0:
            z_ = []

        '# x shape = (batch size,1,signal_len,1)'
        for x, y in train_loader:
            encoder.zero_grad()
            decoder.zero_grad()
            x, y = x.to(device), y.to(device) # x = (batch,1,signal_len,1)
            y_numpy = y.detach().cpu().numpy()
            #y_numpy = y.detach().numpy() 이걸로 해도 노상관 detach 의미 정확히 알기

            '#1 Recon.Loss -------------------------------------------------------------------------------------------------'

            z = encoder(x)

            # latent를 저장하기 위한 코드
            # if epoch == epochs-1:
            #     print(epoch)
            #     z_.append(z.detach())

            if epoch % 5 == 0:
                z_.append(z.detach())


            x_hat = decoder(z)

            mse = criterion(x_hat,x)

            '#2 Shuffle Recon.Loss -------------------------------------------------------------------------------------------------'

            #2-1 0~6(정상과 이상 모두 포함)까지의 label 중 한개 랜덤 선택
            random_label = np.random.choice(7, 1)
            x_choice = train_x[train_y == random_label]
            y_choice = train_y[train_y == random_label]

            # 2-2
            x_chocie_len = len(x_choice)
            sample_size = min(x_chocie_len, batch_size) # 100 -> batch_size
            shuffle = np.random.choice(list(range(len(x_choice))), sample_size, replace=False).astype(int) # replace=False -> 비복원추출

            x_sample = x_choice[shuffle] # x_chocie 최대 100개만 순서 섞어서 추출
            y_sample = y_choice[shuffle] # y_chocie 최대 100개만 순서 섞어서 추출

            x_sample_len = len(x_sample)

            x_sample_minus = np.arange(1, x_sample_len) #x_sample_minus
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

            x_sample = x_sample.detach().cpu().numpy()

            z_sample_new = (x_sample[[change_order], :])  #x_sample을 encoder 후 z를 순서 바꿈
            z_sample_new = np.squeeze(z_sample_new)
            # print('xc enc ',xc_enc.shape)

            z_sample_new = torch.Tensor(z_sample_new)
            z_sample_new = z_sample_new.to(device)

            x_sample_hat = decoder(z_sample_new)

            mse2 = criterion(x_sample_hat, x_sample_new) #순서

            comb_loss = mse2 + mse
            comb_loss.backward()

            enc_optim.step()
            dec_optim.step()


            ##먼가 이상... x.size(0)없어도 될거같은데 ....###############################################
            sum_loss += comb_loss.item() * x.size(0)
            mse_loss += mse.item() * x.size(0)
            mse2_loss += mse2.item() * x.size(0)
            ########################################################################
        sum_loss = sum_loss / len(train_loader)
        mse_loss = mse_loss / len(train_loader)
        mse2_loss = mse2_loss / len(train_loader)


        if epoch % 5 == 0:
            print('Epoch: {} \tSum Loss: {:.3f} \tmse loss: {:.3f} \tmse2 loss: {:.3f}'.format(epoch, sum_loss, mse_loss,mse2_loss))


        # latent 저장

        # z_ = z_.detach().cpu().numpy()
        # np.save('C:/Users/com/Desktop/pytorch/latent/latent_{}.npy'.format(epoch), z_)

        # best model 저장
        # if sum_loss < save_loss :

        z_ = torch.cat(z_, dim=0)
        z_ = z_.detach().cpu().numpy()
        np.save('C:/Users/com/Desktop/pytorch/latent/latent_{}.npy'.format(epoch), z_)

    # encoder, decoder 저장
    torch.save(encoder.state_dict(), 'C:/Users/com/Desktop/pytorch/model/save/weak_imbalance/DeepSMOTE/signal/encoder/enc_{}.pth'.format(epoch))
    torch.save(decoder.state_dict(), 'C:/Users/com/Desktop/pytorch/model/save/weak_imbalance/DeepSMOTE/signal/decoder/dec_{}.pth'.format(epoch))

    return z_

# Suffled recon loss ->[suffle 안 된 것과 <-> suffle 된 것의 hat  ex - b4, b7, b9 <-> b7 hat, b4 hat, b9 hat]
def Train_save_2(encoder,decoder,learing_rate,epochs,batch_size,train_x,train_y,train_loader,save_loss):
    # encoder = Encoder3().to(device)
    # decoder = Encoder3().to(device)

    criterion = nn.MSELoss()
    criterion = criterion.to(device)

    enc_optim = torch.optim.Adam(encoder.parameters(), lr=learing_rate)
    dec_optim = torch.optim.Adam(decoder.parameters(), lr=learing_rate)

    # enc_optim = torch.optim.Adam(encoder.parameters(), lr=learing_rate, betas=(0.5, 0.999))
    # dec_optim = torch.optim.Adam(decoder.parameters(), lr=learing_rate, betas=(0.5, 0.999))

    for epoch in range(epochs):
        sum_loss = 0.0
        mse_loss = 0.0
        mse2_loss = 0.0  # discr -> discriminator

        # train for one epoch -- set nets to train mode
        encoder.train()
        decoder.train()

        for x, y in train_loader:
            encoder.zero_grad()
            decoder.zero_grad()
            x, y = x.to(device), y.to(device) # x = (batch,1,signal_len,1)
            y_numpy = y.detach().cpu().numpy()
            # y_numpy = y.numpy().to(device) 이걸로 해도 상관없음 detach 의미 정확히 알기

            '#1 Recon.Loss -------------------------------------------------------------------------------------------------'

            z = encoder(x)
            x_hat = decoder(z)

            mse = criterion(x_hat,x)

            '#2 Shuffle Recon.Loss -------------------------------------------------------------------------------------------------'

            random_label = np.random.choice(7, 1) # 0~6까지의 label중 한개 랜덤 선택

            x_choice = train_x[train_y == random_label]
            y_choice = train_y[train_y == random_label]

            x_chocie_len = len(x_choice)
            sample_size = min(x_chocie_len, batch_size) # 100 -> batch_size
            shuffle = np.random.choice(list(range(len(x_choice))), sample_size, replace=False).astype(int) #replace=False -> 비복원추출

            x_sample = x_choice[shuffle] # x_chocie 최대 100개만 순서 섞어서 추출
            y_sample = y_choice[shuffle] # y_chocie 최대 100개만 순서 섞어서 추출

            x_sample_len = len(x_sample)

            # x_sample_train = suffled recon loss 계산에 맞는 x_sample
            x_sample_train = x_sample.reshape(-1, x_sample_len, 10240)
            x_sample_train = x_sample_train.reshape(x_sample_train.shape[1], x_sample_train.shape[0], x_sample_train.shape[2], 1)
            x_sample_train = torch.Tensor(x_sample_train)
            x_sample_train = x_sample_train.to(device)

            x_sample_minus = np.arange(1, x_sample_len) #x_sample_minus
            change_order = np.append(x_sample_minus, 0)

            x_sample_new = (x_sample[[change_order], :]) # x_sample_new -> x_sample에서 순서를 한개씩 민 거
            x_sample_new = x_sample_new.reshape(x_sample_new.shape[1], x_sample_new.shape[0], x_sample_new.shape[2],1)

            x_sample_new = torch.Tensor(x_sample_new)
            x_sample_new = x_sample_new.to(device)

            # encode xclass to feature space
            x_sample = torch.Tensor(x_sample)
            x_sample = x_sample.to(device)
            x_sample = x_sample.reshape(x_sample.shape[0], 1, x_sample.shape[1],1)
            x_sample = encoder(x_sample)
            # print('xclass ',xclass.shape)

            x_sample = x_sample.detach().cpu().numpy()

            z_sample_new = (x_sample[[change_order], :])  #x_sample을 encoder 후 z를 순서 바꿈
            z_sample_new = np.squeeze(z_sample_new)
            # print('xc enc ',xc_enc.shape)

            z_sample_new = torch.Tensor(z_sample_new)
            z_sample_new = z_sample_new.to(device)

            x_sample_hat = decoder(z_sample_new)

            mse2 = criterion(x_sample_hat, x_sample_train) #순서

            comb_loss = mse2 + mse
            comb_loss.backward()

            enc_optim.step()
            dec_optim.step()


            sum_loss += comb_loss.item() * x.size(0)
            mse_loss += mse.item() * x.size(0)
            mse2_loss += mse2.item() * x.size(0)
            ########################################################################
        sum_loss = sum_loss / len(train_loader)
        mse_loss = mse_loss / len(train_loader)
        mse2_loss = mse2_loss / len(train_loader)

        if epoch % 5 == 0:
            print('Epoch: {} \tSum Loss: {:.3f} \tmse loss: {:.3f} \tmse2 loss: {:.3f}'.format(epoch, sum_loss, mse_loss,mse2_loss))

          # ????

        # best model 저장
        # if sum_loss < save_loss :
    torch.save(encoder.state_dict(), 'C:/Users/com/Desktop/pytorch/model/save/weak_imbalance/DeepSMOTE/signal/encoder/enc_{}.pth'.format(epoch))
    torch.save(decoder.state_dict(), 'C:/Users/com/Desktop/pytorch/model/save/weak_imbalance/DeepSMOTE/signal/decoder/dec_{}.pth'.format(epoch))


    # return x,x_hat,x_sample_new,x_sample_hat

# Suffled recon loss -> latent에서 순서 섞는거 없애고, 같은 클래스 내에서만 계산하는 기능만 유지
def Train_save_3(encoder,decoder,learing_rate,epochs,batch_size,train_x,train_y,train_loader,save_loss):
    # encoder = Encoder3().to(device)
    # decoder = Encoder3().to(device)

    criterion = nn.MSELoss()
    criterion = criterion.to(device)

    enc_optim = torch.optim.Adam(encoder.parameters(), lr=learing_rate)
    dec_optim = torch.optim.Adam(decoder.parameters(), lr=learing_rate)

    # enc_optim = torch.optim.Adam(encoder.parameters(), lr=learing_rate, betas=(0.5, 0.999))
    # dec_optim = torch.optim.Adam(decoder.parameters(), lr=learing_rate, betas=(0.5, 0.999))

    for epoch in range(epochs):
        sum_loss = 0.0
        mse_loss = 0.0
        mse2_loss = 0.0  # discr -> discriminator

        # train for one epoch -- set nets to train mode
        encoder.train()
        decoder.train()

        for x, y in train_loader:
            encoder.zero_grad()
            decoder.zero_grad()
            x, y = x.to(device), y.to(device)
            y_numpy = y.detach().cpu().numpy()
            # y_numpy = y.numpy().to(device) 이걸로 해도 상관없음 detach 의미 정확히 알기

            '#1 Recon.Loss -------------------------------------------------------------------------------------------------'

            z = encoder(x)  # x = (batch size,1,signal_len,1) -> z = (batch size, 100)
            x_hat = decoder(z) # z = (batch size, 100) -> x_hat = (batch size,1,signal_len,1)

            mse = criterion(x_hat,x)

            '#2 Shuffle Recon.Loss -------------------------------------------------------------------------------------------------'

            # 2-1 0~6(정상과 이상 모두 포함)까지의 label중 한개 랜덤 선택
            random_label = np.random.choice(7, 1)  # 0~6까지의 label중 한개 랜덤 선택

            x_choice = train_x[train_y == random_label]
            y_choice = train_y[train_y == random_label]

            x_chocie_len = len(x_choice)
            sample_size = min(x_chocie_len, batch_size)  # 100 -> batch_size
            shuffle = np.random.choice(list(range(len(x_choice))), sample_size, replace=False).astype(int)  # replace=False -> 비복원추출

            x_sample = x_choice[shuffle]  # x_chocie 최대 100개만 순서 섞어서 추출
            y_sample = y_choice[shuffle]  # y_chocie 최대 100개만 순서 섞어서 추출

            x_sample = x_sample.reshape(x_sample.shape[0], 1, x_sample.shape[1], 1)
            x_sample = torch.Tensor(x_sample)
            x_sample = x_sample.to(device)

            z_sample = encoder(x_sample)
            x_sample_hat = decoder(z_sample)

            mse2 = criterion(x_sample_hat, x_sample)  # 순서

            comb_loss = mse2 + mse
            comb_loss.backward()

            enc_optim.step()
            dec_optim.step()


            ##먼가 이상... x.size(0)없어도 될거같은데 ....###############################################
            sum_loss += comb_loss.item() * x.size(0)
            mse_loss += mse.item() * x.size(0)
            mse2_loss += mse2.item() * x.size(0)
            ########################################################################
        sum_loss = sum_loss / len(train_loader)
        mse_loss = mse_loss / len(train_loader)
        mse2_loss = mse2_loss / len(train_loader)

        if epoch % 5 == 0:
            print('Epoch: {} \tSum Loss: {:.3f} \tmse loss: {:.3f} \tmse2 loss: {:.3f}'.format(epoch, sum_loss, mse_loss,mse2_loss))

          # ????

        # best model 저장
        # if sum_loss < save_loss :
    torch.save(encoder.state_dict(), 'C:/Users/com/Desktop/pytorch/model/save/weak_imbalance/DeepSMOTE/signal/encoder/enc_{}.pth'.format(epoch))
    torch.save(decoder.state_dict(), 'C:/Users/com/Desktop/pytorch/model/save/weak_imbalance/DeepSMOTE/signal/decoder/dec_{}.pth'.format(epoch))

            # best_loss = sum_loss

    # return x,x_hat,x_sample_new,x_sample_hat

# Suffled recon loss 없는 버전
def NOT_shuffle_train_save(encoder,decoder,learing_rate,epochs,batch_size,train_x,train_y,train_loader,save_loss):
    # encoder = Encoder3().to(device)
    # decoder = Encoder3().to(device)

    criterion = nn.MSELoss()
    criterion = criterion.to(device)

    enc_optim = torch.optim.Adam(encoder.parameters(), lr=learing_rate)
    dec_optim = torch.optim.Adam(decoder.parameters(), lr=learing_rate)

    # enc_optim = torch.optim.Adam(encoder.parameters(), lr=learing_rate, betas=(0.5, 0.999))
    # dec_optim = torch.optim.Adam(decoder.parameters(), lr=learing_rate, betas=(0.5, 0.999))

    for epoch in range(epochs):
        mse_loss = 0.0

        # train for one epoch -- set nets to train mode
        encoder.train()
        decoder.train()

        for x, y in train_loader:
            encoder.zero_grad()
            decoder.zero_grad()
            x, y = x.to(device), y.to(device) # x = (batch,1,signal_len,1)
            y_numpy = y.detach().cpu().numpy()

            '#1 Recon.Loss -------------------------------------------------------------------------------------------------'

            z = encoder(x)
            x_hat = decoder(z)

            mse = criterion(x_hat,x)

            mse.backward()

            enc_optim.step()
            dec_optim.step()

            ##먼가 이상... x.size(0)없어도 될거같은데 ....###############################################
            mse_loss += mse.item() * x.size(0)
            ########################################################################
        mse_loss = mse_loss / len(train_loader)


        if epoch % 5 == 0:
            print('Epoch: {} \tMSE Loss: {:.3f} '.format(epoch, mse_loss))

          # ????

        # best model 저장
        # if sum_loss < save_loss :
    torch.save(encoder.state_dict(), 'C:/Users/com/Desktop/pytorch/model/save/weak_imbalance/DeepSMOTE/signal/encoder/enc_{}.pth'.format(epoch))
    torch.save(decoder.state_dict(), 'C:/Users/com/Desktop/pytorch/model/save/weak_imbalance/DeepSMOTE/signal/decoder/dec_{}.pth'.format(epoch))

            # best_loss = sum_loss

    # return x,x_hat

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

def G_SM2(X, k, n_to_sample, cl):
    # fitting the model
    nn = NearestNeighbors(n_neighbors=k, n_jobs=1)
    nn.fit(X)
    distance, index = nn.kneighbors(X)  # -> 이웃들의 거리와 인덱스

    # generating samples
    base_indices = np.random.choice(list(range(len(X))), n_to_sample)  # -> 생성하고 싶은 갯수만큼 데이터를 중복허용하여 선택
    neighbor_indices = np.random.choice(list(range(1, k)), n_to_sample)

    X_base = X[base_indices]
    X_neighbor = X[index[base_indices, neighbor_indices]]

    samples = X_base + np.multiply(np.random.rand(n_to_sample, 1), X_neighbor - X_base)

    # use 10 as label because 0 to 9 real classes and 1 fake/smoted = 10
    return samples, [cl] * n_to_sample

def Agumentation(encoder,decoder,train_x,train_y,enc_type,dec_type,generated_num,k):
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

def Borderline_Agumentation(encoder, decoder, Train_x, Train_y, enc_type, dec_type, generated_num, k):
    Train_x = Train_x.reshape(Train_x.shape[0], 1, -1, 1)

    # 모델 경로 설정
    os.chdir('C:/Users/com/Desktop/pytorch/model/save/weak_imbalance/DeepSMOTE/signal/encoder')
    ENC_PATH = os.getcwd()
    enc_path = os.path.join(ENC_PATH, enc_type)

    os.chdir('C:/Users/com/Desktop/pytorch/model/save/weak_imbalance/DeepSMOTE/signal/decoder')
    DEC_PATH = os.getcwd()
    dec_path = os.path.join(DEC_PATH, dec_type)

    # 모델의 가중치만 가져오기
    encoder.load_state_dict(torch.load(enc_path), strict=False)
    decoder.load_state_dict(torch.load(dec_path), strict=False)

    encoder.eval()
    decoder.eval()

    # 각 클래스별 데이터 갯수 확인
    labels = [0, 1, 2, 3, 4, 5, 6]
    label_num = []

    # 생성되는 x,y 저장
    generated_x = []
    generated_y = []

    with torch.no_grad():
        for i in range(len(labels)):
            label = np.where(Train_y == labels[i])
            num = len(label[0])
            label_num.append(num)

        ## borderline 계산용 -----------------------------------------------------------
        all_class_latent = np.empty((0, 100))  # 빈 array 생성 -> latent space에서 (~,100) 형태기 때문에 (~,100) 꼴로 빈 array 생성

        all_class_input = torch.Tensor(Train_x)
        all_class_input = all_class_input.to(device)

        # CUDA MEMORY OUT으로 데이터를 조금씩 encoder에 넣음
        a = int(len(Train_x) / 600) + 1  # range를 데이터의 갯수에 따라 유동적으로 돌기 위해서 정의함

        for i in range(a):
            part_class = all_class_input[600 * (i):600 * (i + 1)]
            part_class = part_class.to(device)
            part_class = encoder(part_class)
            part_class = part_class.detach().cpu().numpy()
            all_class_latent = np.append(all_class_latent, part_class, axis=0)

        ## Smote 용 ---------------------------------------------------------------------------
        for i in range(1, len(labels)):

            # xclass, yclass = Get_minor_class(Train_x,Train_y,i)
            # xclass = torch.Tensor(xclass)
            # xclass = xclass.to(device)
            # xclass = encoder(xclass)
            # xclass = xclass.detach().cpu().numpy()

            minor_index = np.where(Train_y == i)[0]
            major_index = np.where(Train_y != i)[0]

            nn = NearestNeighbors(n_neighbors=k + 1, n_jobs=1)
            nn.fit(all_class_latent)
            dist, ind = nn.kneighbors(all_class_latent)  # 모든 클래스에 대한 이웃
            ind = ind[:, 1:]
            knn_ind = ind[minor_index]  # 모든 클래스의 이웃 중 minor 클래스의 이웃만 따로 분리

            minor_index_list = minor_index.tolist()
            knn_ind_list = knn_ind.tolist()

            knn_minor_list = []  # 이웃 중 minority인 이웃의 수를 계산하기 위한 list

            for i in knn_ind_list:
                for j in i:
                    if j in minor_index_list:
                        knn_minor_list.append(1)
                    else:
                        knn_minor_list.append(0)

            knn_minor = np.array(knn_minor_list)
            knn_minor = knn_minor.reshape(-1, k)
            knn_minor_sum = knn_minor.sum(axis=1)  # 이웃이 minority인 갯수

            danger_index = np.where((knn_minor_sum >= 1) & (knn_minor_sum < k))[0]  # danger한 지역 인덱스
            minor_danger = minor_index[danger_index]  # minor index 중 danger에 위치한 index

            danger_class = Train_x[minor_danger]
            danger_class = torch.Tensor(danger_class)
            danger_class = danger_class.to(device)
            danger_class = encoder(danger_class)
            danger_class = danger_class.detach().cpu().numpy()

            n = generated_num  # 생성할 데이터 갯수
            xsamp, ysamp = G_SM2(danger_class, k, n, i)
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
        Train_x = Train_x.reshape(Train_x.shape[0], -1)

        sum_x = np.vstack((total_generated_x, Train_x))
        sum_y = np.hstack((total_generated_y, Train_y))

        return total_generated_x, total_generated_y

def ex_Borderline_Agumentation(encoder, decoder, Train_x, Train_y, enc_type, dec_type, generated_num, k):
    Train_x = Train_x.reshape(Train_x.shape[0], 1, -1, 1)

    # 모델 경로 설정
    os.chdir('C:/Users/com/Desktop/pytorch/model/save/weak_imbalance/DeepSMOTE/signal/encoder')
    ENC_PATH = os.getcwd()
    enc_path = os.path.join(ENC_PATH, enc_type)

    os.chdir('C:/Users/com/Desktop/pytorch/model/save/weak_imbalance/DeepSMOTE/signal/decoder')
    DEC_PATH = os.getcwd()
    dec_path = os.path.join(DEC_PATH, dec_type)

    # 모델의 가중치만 가져오기
    encoder.load_state_dict(torch.load(enc_path), strict=False)
    decoder.load_state_dict(torch.load(dec_path), strict=False)

    encoder.eval()
    decoder.eval()

    # 각 클래스별 데이터 갯수 확인
    labels = [0, 1, 2, 3, 4, 5, 6]
    label_num = []

    # 생성되는 x,y 저장
    generated_x = []
    generated_y = []

    with torch.no_grad():
        for i in range(len(labels)):
            label = np.where(Train_y == labels[i])
            num = len(label[0])
            label_num.append(num)

        ## borderline 계산용 -----------------------------------------------------------
        all_class_latent = np.empty((0, 100))  # 빈 array 생성 -> latent space에서 (~,100) 형태기 때문에 (~,100) 꼴로 빈 array 생성

        all_class_input = torch.Tensor(Train_x)
        all_class_input = all_class_input.to(device)

        # CUDA MEMORY OUT으로 데이터를 조금씩 encoder에 넣음
        a = int(len(Train_x) / 600) + 1  # range를 데이터의 갯수에 따라 유동적으로 돌기 위해서 정의함

        for i in range(a):
            part_class = all_class_input[600 * (i):600 * (i + 1)]
            part_class = part_class.to(device)
            part_class = encoder(part_class)
            part_class = part_class.detach().cpu().numpy()
            all_class_latent = np.append(all_class_latent, part_class, axis=0)

        ## Smote 용 ---------------------------------------------------------------------------
        for i in range(1, len(labels)):

            # xclass, yclass = Get_minor_class(Train_x,Train_y,i)
            # xclass = torch.Tensor(xclass)
            # xclass = xclass.to(device)
            # xclass = encoder(xclass)
            # xclass = xclass.detach().cpu().numpy()

            minor_index = np.where(Train_y == i)[0]
            major_index = np.where(Train_y != i)[0]

            nn = NearestNeighbors(n_neighbors=k + 1, n_jobs=1)
            nn.fit(all_class_latent)
            dist, ind = nn.kneighbors(all_class_latent)  # 모든 클래스에 대한 이웃
            ind = ind[:, 1:]
            knn_ind = ind[minor_index]  # 모든 클래스의 이웃 중 minor 클래스의 이웃만 따로 분리

            minor_index_list = minor_index.tolist()
            knn_ind_list = knn_ind.tolist()

            knn_minor_list = []  # 이웃 중 minority인 이웃의 수를 계산하기 위한 list

            for i in knn_ind_list:
                for j in i:
                    if j in minor_index_list:
                        knn_minor_list.append(1)
                    else:
                        knn_minor_list.append(0)

            knn_minor = np.array(knn_minor_list)
            knn_minor = knn_minor.reshape(-1, k)
            knn_minor_sum = knn_minor.sum(axis=1)  # 이웃이 minority인 갯수

            danger_index = np.where((knn_minor_sum >= 1) & (knn_minor_sum < k))[0]  # danger한 지역 인덱스
            minor_danger = minor_index[danger_index]  # minor index 중 danger에 위치한 index

            danger_class = Train_x[minor_danger]
            danger_class = torch.Tensor(danger_class)
            danger_class = danger_class.to(device)
            danger_class = encoder(danger_class)
            danger_class = danger_class.detach().cpu().numpy()

            n = generated_num  # 생성할 데이터 갯수
            xsamp, ysamp = G_SM2(danger_class, k, n, i)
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
        Train_x = Train_x.reshape(Train_x.shape[0], -1)

        sum_x = np.vstack((total_generated_x, Train_x))
        sum_y = np.hstack((total_generated_y, Train_y))

        return total_generated_x, total_generated_y

# -----------------------------------------------------------------------------------------------------------------------

#모델 구조 확인
# enc = Encoder3().to(device)
# dec = Decoder3().to(device)
#
# #summary(your_model, input_size = (chnnels, H, W))
# summary(model = enc, input_size=(1,10240,1))
# summary(model = dec, input_size=(512,100))

def Only_train(encoder,decoder,epochs,batch_size,train_x,train_y,train_loader,loss):
    # encoder = Enc().to(device)
    # decoder = Dec().to(device)

    criterion = nn.MSELoss()
    criterion = criterion.to(device)

    enc_optim = torch.optim.Adam(encoder.parameters(), lr=0.0002)
    dec_optim = torch.optim.Adam(decoder.parameters(), lr=0.0002)

    for epoch in range(epochs):
        sum_loss = 0.0
        mse_loss = 0.0
        mse2_loss = 0.0  # discr -> discriminator

        # train for one epoch -- set nets to train mode
        encoder.train()
        decoder.train()

        for x, y in train_loader:
            encoder.zero_grad()
            decoder.zero_grad()
            x, y = x.to(device), y.to(device) # x = (batch,1,signal_len,1)
            y_numpy = y.detach().cpu().numpy()

            z = encoder(x)
            x_hat = decoder(z)

            mse = criterion(x_hat,x)

            random_label = np.random.choice(7, 1) # 0~6까지의 label중 한개 랜덤 선택

            x_choice = train_x[train_y == random_label]
            y_choice = train_y[train_y == random_label]

            x_chocie_len = len(x_choice)
            sample_size = min(x_chocie_len, batch_size) # 100 -> batch_size
            shuffle = np.random.choice(list(range(len(x_choice))), sample_size, replace=False).astype(int)  # ind ->

            x_sample = x_choice[shuffle] # x_chocie 최대 100개만 순서 섞어서 추출
            y_sample = y_choice[shuffle] # y_chocie 최대 100개만 순서 섞어서 추출

            x_sample_len = len(x_sample)

            x_sample_minus = np.arange(1, x_sample_len) #x_sample_minus
            change_order = np.append(x_sample_minus, 0)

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

            x_sample = x_sample.detach().cpu().numpy()

            z_sample_new = (x_sample[[change_order], :])  #x_sample을 encoder 후 z를 순서 바꿈
            z_sample_new = np.squeeze(z_sample_new)
            # print('xc enc ',xc_enc.shape)

            z_sample_new = torch.Tensor(z_sample_new)
            z_sample_new = z_sample_new.to(device)

            x_sample_hat = decoder(z_sample_new)

            mse2 = criterion(x_sample_hat, x_sample_new)

            comb_loss = mse2 + mse
            comb_loss.backward()

            enc_optim.step()
            dec_optim.step()

            enc_optim.zero_grad()
            dec_optim.zero_grad()

            sum_loss += comb_loss.item() * x.size(0)
            mse_loss += mse.item() * x.size(0)
            mse2_loss += mse2.item() * x.size(0)

        sum_loss = sum_loss / len(train_loader)
        mse_loss = mse_loss / len(train_loader)
        mse2_loss = mse2_loss / len(train_loader)

        if epoch % 5 == 0:
            print('Epoch: {} \tSum Loss: {:.3f} \tmse loss: {:.3f} \tmse2 loss: {:.3f}'.format(epoch, sum_loss, mse_loss,mse2_loss))

    return x,x_hat,x_sample_new,x_sample_hat



'#########====================================================================='
