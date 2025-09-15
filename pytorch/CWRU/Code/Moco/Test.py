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


class Encoder(nn.Module):
    def __init__(self):
        super(Encoder, self).__init__()

        self.features = nn.Sequential(

            # size 1024->256
            nn.Conv2d(in_channels=1, out_channels=64, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            # nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            # nn.Tanh(),
            # nn.ReLU(True),
            # nn.Dropout(0.3),
            nn.MaxPool2d(1, 2),

            # size 256->64
            nn.Conv2d(64,128,kernel_size=(4,1),stride=(2,1),padding=(1,0), bias=False),
            # nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            # nn.Tanh(),
            # nn.ReLU(True),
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
            nn.Linear(64 * 128, 100))

    def forward(self, x):
         x = self.features(x)
         x = x.view(-1, 64 * 128)
         x = self.classifier(x)

         return x
class Decoder(nn.Module):
    def __init__(self):
        super(Decoder, self).__init__()

        self.fc = nn.Sequential(
            nn.Linear(100, 128 * 64 * 1),
            nn.ReLU())

        # deconvolutional filters, essentially inverse of convolutional filters
        self.deconv = nn.Sequential(

            #size 64->256
            nn.ConvTranspose2d(in_channels=128, out_channels=64, kernel_size=(8, 1), stride=(4, 1), padding=(2, 0), bias=False),
            # nn.BatchNorm2d(64),
            # nn.ReLU(True),
            nn.LeakyReLU(0.2, inplace=True),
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
            nn.LeakyReLU(0.2, inplace=True),
            # nn.Tanh(),
            # nn.ReLU(True),
            # nn.Dropout(0.3),
            nn.MaxPool2d(1, 2),

            # size 256->64
            nn.Conv2d(64, 128, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            # nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            # nn.Tanh(),
            # nn.ReLU(True),
            # nn.Dropout(0.3),
            nn.MaxPool2d(1, 2),

            # size 64->16
            nn.Conv2d(128, 256, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            # nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            # nn.Tanh(),
            # nn.ReLU(True),
            # nn.Dropout(0.3),
            nn.MaxPool2d(1, 2))

        # final layer is fully connected
        self.classifier = nn.Sequential(
            nn.Linear(16 * 256, 100))

    def forward(self, x):
        x = self.features(x)
        x = x.view(-1, 16 * 256)
        x = self.classifier(x)

        return x
class Decoder_2(nn.Module):
    def __init__(self):
        super(Decoder_2, self).__init__()

        self.fc = nn.Sequential(
            nn.Linear(100, 256 * 16 * 1),
            nn.ReLU())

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

class Latent_lincls(nn.Module):
    def __init__(self):
        super(Latent_lincls, self).__init__()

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

#16 class 활용
class Latent_lincls_2(nn.Module):
    def __init__(self):
        super(Latent_lincls_2, self).__init__()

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


def Imbal_sampling(normal_path,de_path,x,y, imbal_raio,split_ratio):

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
def MoCo_train_2(query, key, model_q, model_k,device,K, moco_batchsize,moco_lr, moco_epoch,model_path,moco_name,loss_,temp=0.07,):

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

#end-to-end 용, ete는 trainset(tr_x, query,key tr_y)꼴이 다르기 때문에 따로 만들어줌, moco trainset(query,key)
def etd_initialize_queue(model_k, device, train_loader, K):
    queue = torch.zeros((0, 100), dtype=torch.float)        #queue_size = (0, latent_size)
    queue = queue.to(device)

    for data,y in (train_loader):
        x_k = data[2]
        x_k = x_k.to(device)
        k = model_k(x_k)
        k = k.detach()
        queue = queue_data(queue, k)
        queue = dequeue_data(queue, K)

    return queue
def momentum_update(model_q, model_k08 , beta=0.999):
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
def latent(te_x,te_y,model_q,model_path,model_,plt_dir,plt_):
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

#class 6개용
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

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
normal_path = 'D:\\Data\\CWRU\\normalize\\Overlap_N'
de_path = 'D:\\Data\\CWRU\\normalize\\12k_DE'

x = ['B28_x','B21_x','B14_x','B7_x','I28_x','I21_x','I14_x','I7_x','O21_3_x','O21_6_x',
     'O21_12_x','O14_6_x','O7_3_x','O7_6_x','O7_12_x']
y = ['B28_y','B21_y','B14_y','B7_y','I28_y','I21_y','I14_y','I7_y','O21_3_y','O21_6_y',
     'O21_12_y','O14_6_y','O7_3_y','O7_6_y','O7_12_y']

imbal_ratio = 1/100
split_ratio = 8 # tr/te 비율

Tr_x, Tr_y, Te_x, Te_y =Imbal_sampling(normal_path,de_path,x,y, imbal_ratio,split_ratio)

query,key = Augmentation(Tr_x,0.5)

model_q = Encoder().to(device)
model_k = copy.deepcopy(model_q)

dir = 'C:\\Users\\com\\Desktop\\pytorch\\model\\save\\moco'
plt_dir = 'C:\\Users\\com\\Desktop\\pytorch\\plot\\moco'
name = 'ex.pth'
plt_name = 'ex.png'

MoCo_train(query,key, model_q,model_k,device,K=300,moco_batchsize=64,moco_lr=0.0001, moco_epoch=10,
           model_path=dir,moco_name=name, loss_=0.0001)

# latent(Te_x, Te_y, model_q, dir, name, plt_dir,plt_name)

G_z, G_y = latent_Oversamp_6(model_q,Tr_x, Tr_y,name,5000,5)

tr_z = latent_tr(Tr_x, model_q, name)
te_z = latent_te(Te_x, model_q, name)

# augmentation
Sum_Train_z = np.concatenate((tr_z, G_z))
Sum_Train_y = np.concatenate((Tr_y, G_y))

trainset = Cnn.Custom_data(Sum_Train_z, Sum_Train_y)
Train_loader = DataLoader(trainset, batch_size=32, shuffle=True)  # 기존 batch 64

testset = Cnn.Custom_data(te_z, Te_y)
Test_loader = DataLoader(testset, batch_size=16, shuffle=True)  # 기존 batch 32

lincls = Latent_lincls().to(device)

confusion, precision, recall, f1 = Cnn.train_eval(Train_loader, Test_loader, lincls, 1e-4, 10)



