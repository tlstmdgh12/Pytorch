import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset,DataLoader
import numpy as np
import warnings
import torch.optim as optim
import time
import math
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
import tqdm
import load.Data_load as load
import MoCo.Simulator.models as model
from sklearn.neighbors import NearestNeighbors
import action.Classification.signal.experiment.Standard_SMOTE as smote
from scipy.signal import savgol_filter
import model.structure.DeepSMOTE as Deep
import model.structure.CNN as Cnn
import pandas as pd
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
warnings.filterwarnings(action='ignore') #userwarning 감추기
torch.cuda.empty_cache() #gpu 캐시 데이터 삭제 - gpu out-of-memory 해결

class Args():
    raw_data_path = 'D:\\Data\\signal_data\\array\\normalization\\10240'

# Major_x, Major_y = load.ONE_sample_Read(Args.raw_data_path)

'# Torch dataset'
# moco train용
class Custom_data(Dataset):
    def __init__(self,x_q,x_k):
        self.x_len = x_q.shape[0]

        self.x_q = x_q.reshape(-1,1,10240,1)
        self.x_q = torch.FloatTensor(self.x_q)         # FloatTensor = 32비트의 부동 소수점 꼴의 텐서 자료형

        self.x_k = x_k.reshape(-1,1,10240,1)
        self.x_k = torch.FloatTensor(self.x_k)

    def __getitem__(self, index):
        x_ =  [self.x_q[index], self.x_k[index]]
        return x_

    def __len__(self):
        return self.x_len

class AE_Custom_data(Dataset):
    def __init__(self,x):
        self.len = x.shape[0]
        self.x = x.reshape(-1,1,10240,1)
        self.x = torch.FloatTensor(self.x)

    def __getitem__(self, index):
        return self.x[index]

    def __len__(self):
        return self.len

class Deep_Custom_data(Dataset):
    def __init__(self,x,y):
        self.len = x.shape[0]
        self.x = x.reshape(-1,1,10240,1)
        self.x = torch.FloatTensor(self.x)
        self.y = torch.LongTensor(y)

    def __getitem__(self, index):
        return self.x[index], self.y[index]

    def __len__(self):
        return self.len

class Test_custom_data(Dataset):
    def __init__(self,x,y):
        self.x = torch.FloatTensor(x)         # FloatTensor = 32비트의 부동 소수점 꼴의 텐서 자료형
        self.x = self.x.reshape(-1,1,10240,1)

        self.y = y
        self.len = self.y.shape[0]

    def __getitem__(self, index):

        return self.x[index], self.y[index]

    def __len__(self):
        return self.len

# moco_deepsmote end-to-end
class End_to_end_custom_data(Dataset):
    def __init__(self, x,x_q,x_k, y):
        self.len = y.shape[0]

        self.x = x.reshape(-1, 1, 10240, 1)
        self.x = torch.FloatTensor(self.x)

        self.x_q = x_q.reshape(-1, 1, 10240, 1)
        self.x_q = torch.FloatTensor(self.x_q)  # FloatTensor = 32비트의 부동 소수점 꼴의 텐서 자료형

        self.x_k = x_k.reshape(-1, 1, 10240, 1)
        self.x_k = torch.FloatTensor(self.x_k)

        self.y = torch.LongTensor(y)

    def __getitem__(self, index):
        # x_aug = [self.x_q[index], self.x_k[index]]
        # return self.x[index], x_aug, self.y[index]

        x_ = [self.x[index], self.x_q[index], self.x_k[index]]
        return x_, self.y[index]

    def __len__(self):
        return self.len

class Latent_custom_data(Dataset):
    def __init__(self,x,y):
        self.len = y.shape[0]
        self.x = x.reshape(-1,1,100,1)
        self.x = torch.FloatTensor(self.x)
        self.y = torch.LongTensor(y)

    def __getitem__(self, index):
        return self.x[index], self.y[index]

    def __len__(self):
        return self.len


'# Data(signal) load'
def Data_load(mj_num, s_mi_num, w_mi_num):
    Tr_Te_ratio = 7  # Train/Test ratio

    # Data sampling ===================================================================================================
    Major_x, Major_y = load.ONE_sample_Read(Args.raw_data_path)[:mj_num]
    Major_x, Major_y = Major_x[:mj_num], Major_y[:mj_num]

    SB_x, SB_y = load.ONE_sample_Read_2(Args.raw_data_path, 'SB_x', 'SB_y')
    SB_x, SB_y = SB_x[:s_mi_num], SB_y[:s_mi_num]

    SI_x, SI_y = load.ONE_sample_Read_2(Args.raw_data_path, 'SI_x', 'SI_y')
    SI_x, SI_y = SI_x[:s_mi_num], SI_y[:s_mi_num]

    SO_x, SO_y = load.ONE_sample_Read_2(Args.raw_data_path, 'SO_x', 'SO_y')
    SO_x, SO_y = SO_x[:s_mi_num], SO_y[:s_mi_num]

    WB_x, WB_y = load.ONE_sample_Read_2(Args.raw_data_path, 'WB_x', 'WB_y')
    WB_x, WB_y = WB_x[:w_mi_num], WB_y[:w_mi_num]

    WI_x, WI_y = load.ONE_sample_Read_2(Args.raw_data_path, 'WI_x', 'WI_y')
    WI_x, WI_y  = WI_x[:w_mi_num], WI_y[:w_mi_num]

    WO_x, WO_y = load.ONE_sample_Read_2(Args.raw_data_path, 'WO_x', 'WO_y')
    WO_x, WO_y = WO_x[:w_mi_num], WO_y[:w_mi_num]

    # Train set =======================================================================================================

    mj_tr_size = int((len(Major_x) / 10) * Tr_Te_ratio)
    s_mi_tr_size = int((len(SB_x) / 10) * Tr_Te_ratio)
    w_mi_tr_size = int((len(WB_x) / 10) * Tr_Te_ratio)

    Tr_mj_x, Tr_mj_y = Major_x[:mj_tr_size], Major_y[:mj_tr_size]

    Tr_sb_x, Tr_sb_y = SB_x[:s_mi_tr_size], SB_y[:s_mi_tr_size]
    Tr_si_x, Tr_si_y = SI_x[:s_mi_tr_size], SI_y[:s_mi_tr_size]
    Tr_so_x, Tr_so_y = SO_x[:s_mi_tr_size], SO_y[:s_mi_tr_size]

    Tr_wb_x, Tr_wb_y = WB_x[:w_mi_tr_size], WB_y[:w_mi_tr_size]
    Tr_wi_x, Tr_wi_y = WI_x[:w_mi_tr_size], WI_y[:w_mi_tr_size]
    Tr_wo_x, Tr_wo_y = WO_x[:w_mi_tr_size], WO_y[:w_mi_tr_size]

    Tr_s_x, Tr_s_y = np.concatenate([Tr_sb_x,Tr_si_x,Tr_so_x]), np.concatenate([Tr_sb_y,Tr_si_y,Tr_so_y])
    Tr_w_x, Tr_w_y = np.concatenate([Tr_wb_x,Tr_wi_x,Tr_wo_x]), np.concatenate([Tr_wb_y,Tr_wi_y,Tr_wo_y])

    Tr_x = [Tr_mj_x,Tr_s_x,Tr_w_x]  # Dataset을 [정상, 강한 이상, 약한 이상]으로 구성
    Tr_y = [Tr_mj_y,Tr_s_y,Tr_w_y]


    # Test set =========================================================================================================
    Te_mj_x, Te_mj_y = Major_x[mj_tr_size:], Major_y[mj_tr_size:]

    Te_sb_x, Te_sb_y = SB_x[s_mi_tr_size:], SB_y[s_mi_tr_size:]
    Te_si_x, Te_si_y = SI_x[s_mi_tr_size:], SI_y[s_mi_tr_size:]
    Te_so_x, Te_so_y = SO_x[s_mi_tr_size:], SO_y[s_mi_tr_size:]

    Te_wb_x, Te_wb_y = WB_x[w_mi_tr_size:], WB_y[w_mi_tr_size:]
    Te_wi_x, Te_wi_y = WI_x[w_mi_tr_size:], WI_y[w_mi_tr_size:]
    Te_wo_x, Te_wo_y = WO_x[w_mi_tr_size:], WO_y[w_mi_tr_size:]

    Te_s_x, Te_s_y = np.concatenate([Te_sb_x,Te_si_x,Te_so_x]), np.concatenate([Te_sb_y,Te_si_y,Te_so_y])
    Te_w_x, Te_w_y = np.concatenate([Te_wb_x,Te_wi_x,Te_wo_x]), np.concatenate([Te_wb_y,Te_wi_y,Te_wo_y])

    Te_x = np.concatenate([Te_mj_x,Te_s_x,Te_w_x]) # Dataset을 [정상, 강한 이상, 약한 이상]으로 구성
    Te_y = np.concatenate([Te_mj_y,Te_s_y,Te_w_y])

    return Tr_x, Tr_y, Te_x, Te_y

#contrastive learning을 Mi로만
def Data_load_2(mj_num, s_mi_num, w_mi_num):
    Tr_Te_ratio = 7  # train/test 비율

    #  Data sampling ===================================================================================================

    Major_x, Major_y = load.ONE_sample_Read(Args.raw_data_path)[:mj_num]
    Major_x, Major_y = Major_x[:mj_num], Major_y[:mj_num]

    SB_x, SB_y = load.ONE_sample_Read_2(Args.raw_data_path, 'SB_x', 'SB_y')
    SB_x, SB_y = SB_x[:s_mi_num], SB_y[:s_mi_num]

    SI_x, SI_y = load.ONE_sample_Read_2(Args.raw_data_path, 'SI_x', 'SI_y')
    SI_x, SI_y = SI_x[:s_mi_num], SI_y[:s_mi_num]

    SO_x, SO_y = load.ONE_sample_Read_2(Args.raw_data_path, 'SO_x', 'SO_y')
    SO_x, SO_y = SO_x[:s_mi_num], SO_y[:s_mi_num]

    WB_x, WB_y = load.ONE_sample_Read_2(Args.raw_data_path, 'WB_x', 'WB_y')
    WB_x, WB_y = WB_x[:w_mi_num], WB_y[:w_mi_num]

    WI_x, WI_y = load.ONE_sample_Read_2(Args.raw_data_path, 'WI_x', 'WI_y')
    WI_x, WI_y = WI_x[:w_mi_num], WI_y[:w_mi_num]

    WO_x, WO_y = load.ONE_sample_Read_2(Args.raw_data_path, 'WO_x', 'WO_y')
    WO_x, WO_y = WO_x[:w_mi_num], WO_y[:w_mi_num]

    # Train data ========================================================================================================

    mj_tr_size = int((len(Major_x) / 10) * Tr_Te_ratio)
    s_mi_tr_size = int((len(SB_x) / 10) * Tr_Te_ratio)
    w_mi_tr_size = int((len(WB_x) / 10) * Tr_Te_ratio)

    Tr_mj_x, Tr_mj_y = Major_x[:mj_tr_size], Major_y[:mj_tr_size]

    Tr_sb_x, Tr_sb_y = SB_x[:s_mi_tr_size], SB_y[:s_mi_tr_size]
    Tr_si_x, Tr_si_y = SI_x[:s_mi_tr_size], SI_y[:s_mi_tr_size]
    Tr_so_x, Tr_so_y = SO_x[:s_mi_tr_size], SO_y[:s_mi_tr_size]

    Tr_wb_x, Tr_wb_y = WB_x[:w_mi_tr_size], WB_y[:w_mi_tr_size]
    Tr_wi_x, Tr_wi_y = WI_x[:w_mi_tr_size], WI_y[:w_mi_tr_size]
    Tr_wo_x, Tr_wo_y = WO_x[:w_mi_tr_size], WO_y[:w_mi_tr_size]

    Tr_s_x, Tr_s_y = np.concatenate([Tr_sb_x, Tr_si_x, Tr_so_x]), np.concatenate([Tr_sb_y, Tr_si_y, Tr_so_y])
    Tr_w_x, Tr_w_y = np.concatenate([Tr_wb_x, Tr_wi_x, Tr_wo_x]), np.concatenate([Tr_wb_y, Tr_wi_y, Tr_wo_y])

    Tr_x = [Tr_mj_x, Tr_s_x, Tr_w_x]
    Tr_y = [Tr_mj_y, Tr_s_y, Tr_w_y]
    mi_Tr_x = [Tr_mj_x[:1],Tr_s_x, Tr_w_x]
    mi_Tr_y = [Tr_mj_y[:1],Tr_s_y, Tr_w_y]

    # Test data =========================================================================================================
    Te_mj_x, Te_mj_y = Major_x[mj_tr_size:], Major_y[mj_tr_size:]

    Te_sb_x, Te_sb_y = SB_x[s_mi_tr_size:], SB_y[s_mi_tr_size:]
    Te_si_x, Te_si_y = SI_x[s_mi_tr_size:], SI_y[s_mi_tr_size:]
    Te_so_x, Te_so_y = SO_x[s_mi_tr_size:], SO_y[s_mi_tr_size:]

    Te_wb_x, Te_wb_y = WB_x[w_mi_tr_size:], WB_y[w_mi_tr_size:]
    Te_wi_x, Te_wi_y = WI_x[w_mi_tr_size:], WI_y[w_mi_tr_size:]
    Te_wo_x, Te_wo_y = WO_x[w_mi_tr_size:], WO_y[w_mi_tr_size:]

    Te_s_x, Te_s_y = np.concatenate([Te_sb_x, Te_si_x, Te_so_x]), np.concatenate([Te_sb_y, Te_si_y, Te_so_y])
    Te_w_x, Te_w_y = np.concatenate([Te_wb_x, Te_wi_x, Te_wo_x]), np.concatenate([Te_wb_y, Te_wi_y, Te_wo_y])

    Te_x = np.concatenate([Te_mj_x, Te_s_x, Te_w_x])
    Te_y = np.concatenate([Te_mj_y, Te_s_y, Te_w_y])

    return mi_Tr_x, mi_Tr_y, Tr_x, Tr_y, Te_x, Te_y

'# Augmentation for moco train'
# Augmentation by noise, smoothing
def Augmentation(*raw_signals, std_ratio):

    '각 signal에서 2개씩 augmentation(query,key) '
    query = []
    key = []

    noise_signals = []
    smoothing_singals = []

    for idx, raw_signal in enumerate(raw_signals):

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

# Augmentation by noise 1, noise 2
def Augmentation_2(*raw_signals, std_ratio_1, std_ratio_2):

    '각 signal에서 2개씩 augmentation(query,key) '
    query = []
    key = []

    noise_signals_1 = []
    noise_signals_2 = []

    for idx, raw_signal in enumerate(raw_signals):

        for sig_idx in range(len(raw_signal)):

            # 원본 데이터
            raw_sig = raw_signal[sig_idx]

            # 가우시안 노이즈 추가한 데이터 1
            std_1 = std_ratio_1
            std_2 = std_ratio_2

            signal_len = len(raw_sig)

            signal_noise_1 = np.zeros(signal_len, dtype=np.float)
            signal_noise_2 = np.zeros(signal_len, dtype=np.float)

            for i in range(signal_len):
                make_noise_1 = np.random.randn()
                set_noise_1 = std_1 * make_noise_1

                signal_noise_1[i] = raw_sig[i] + set_noise_1


            for i in range(signal_len):
                make_noise_2 = np.random.randn()
                set_noise_2 = std_2 * make_noise_2

                signal_noise_2[i] = raw_sig[i] + set_noise_2

            noise_signals_1.append(signal_noise_1)
            noise_signals_2.append(signal_noise_2)

        query = np.array(noise_signals_1)
        key = np.array(noise_signals_2)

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

#moment 값에 따른 각 모델 파라미터 값 업데이트
def momentum_update_M(model_q, model_k, M):
    param_k = model_k.state_dict()
    param_q = model_q.named_parameters()
    for n, q in param_q:
        if n in param_k:
            param_k[n].data.copy_(M * param_k[n].data + (1 - M) * q.data)
    model_k.load_state_dict(param_k)

# '#latent classification'
# def latent_lincls():


'# Oversampling model train'
def MoCo_train(query, key, model_q, model_k, device, K, moco_batchsize, moco_lr, moco_epoch, model_path,moco_name,M,temp=0.07):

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
            l_pos = torch.bmm(q.view(N, 1, -1), k.view(N, -1, 1)) # shape (N,1,1)
            l_neg = torch.mm(q.view(N, -1), queue.T.view(-1, K))  # shape (N,K)

            logits = torch.cat([l_pos.view(N, 1), l_neg], dim=1)  # shape(N,K+1)

            labels = torch.zeros(N, dtype=torch.long)       # positive pair의 label(target)을 0으로 정의
            labels = labels.to(device)

            cross_entropy_loss = nn.CrossEntropyLoss()      # CrossEntropyLoss = softmax + cross-entropy
            loss = cross_entropy_loss(logits / temp, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * x_q.size(0)

            momentum_update_M(model_q, model_k, M)

            queue = queue_data(queue, k)
            queue = dequeue_data(queue,K)

        scheduler.step()    # scheduler는 epoch마다 step!

        total_loss /= len(trainloader)

        print(f'MoCo Epoch : {epoch+1}  Loss : {total_loss:.3f}')

        train_end_time = time.time() - train_start_time
        # print('MoCo 1회 train에 소요된 시간 ... : {:.2f}'.format(train_end_time))

    torch.save(model_q.state_dict(), os.path.join(model_path, moco_name))

# moco_AE end-to-end로 pretrained
def MoCo_AE(query, key, model_q, model_k, dec, device,K, moco_batchsize,moco_lr, moco_epoch,model_path,moco_name,dec_name,temp=0.07):

    trainset = Custom_data(query, key)
    trainloader = DataLoader(trainset, batch_size=moco_batchsize, shuffle=True)

    model_q_optim = optim.Adam(model_q.parameters(), lr=moco_lr, weight_decay=0.0001)  # weight_decay = overfitting 방지용
    dec_optim = optim.Adam(dec.parameters(), lr=moco_lr)

    criterion = nn.MSELoss()
    criterion = criterion.to(device)

    queue = initialize_queue(model_k, device, trainloader, K)

    for epoch in range(moco_epoch):
        model_q.train()
        dec.train()

        total_loss = 0
        InfoECE_loss = 0
        MSE_loss = 0

        for data in trainloader:

            '#1 MoCo train'
            x_q = data[0]
            x_k = data[1]

            x_q, x_k = x_q.to(device), x_k.to(device)
            q = model_q(x_q)
            k = model_k(x_k)
            k = k.detach()

            N = data[0].shape[0]
            K = queue.shape[0]
            l_pos = torch.bmm(q.view(N, 1, -1), k.view(N, -1, 1))
            l_neg = torch.mm(q.view(N, -1), queue.T.view(-1, K))

            logits = torch.cat([l_pos.view(N, 1), l_neg], dim=1)

            labels = torch.zeros(N, dtype=torch.long)
            labels = labels.to(device)

            cross_entropy_loss = nn.CrossEntropyLoss()
            info_loss = cross_entropy_loss(logits / temp, labels)

            '#2 AE train'
            x_q_z = model_q(x_q)
            x_q_hat = dec(x_q_z)

            x_k_z = model_q(x_k)
            x_k_hat = dec(x_k_z)

            x_sum = torch.cat([x_q, x_k],dim=0)
            x_sum_hat = torch.cat([x_q_hat, x_k_hat],dim=0)

            mse = criterion(x_sum, x_sum_hat)

            comb_loss = info_loss + mse

            model_q.zero_grad()
            dec.zero_grad()

            comb_loss.backward()

            model_q_optim.step()
            dec_optim.step()

            momentum_update_M(model_q, model_k)

            queue = queue_data(queue, k)
            queue = dequeue_data(queue, K)

            InfoECE_loss += info_loss.item() * x_q.size(0)
            MSE_loss += mse.item() * (x_q.size(0)*2)
            # total_loss += InfoECE_loss + MSE_loss

        InfoECE_loss = InfoECE_loss / len(trainloader)
        MSE_loss = MSE_loss / len(trainloader)
        # total_loss = total_loss / len(trainloader)

        print(f'MoCo_AE Epoch : {epoch+1}  MSE_loss : {MSE_loss:.3f} Info_loss : {InfoECE_loss:.3f}')


    torch.save(model_q.state_dict(), os.path.join(model_path, moco_name))
    torch.save(dec.state_dict(), os.path.join(model_path, dec_name))

def AE_train(enc,dec,device,tr_x,ae_lr,ae_batch_size,ae_epochs):
    model_path = '/model/save/moco'  # model 상위 경로는 고정/전부 한 폴더 저장

    criterion = nn.MSELoss()
    criterion = criterion.to(device)

    enc_optim = torch.optim.Adam(enc.parameters(), lr=ae_lr)
    dec_optim = torch.optim.Adam(dec.parameters(), lr=ae_lr)

    tr_x = np.concatenate([tr_x[0], tr_x[1], tr_x[2]])

    ae_trainset = AE_Custom_data(tr_x)
    ae_trainloader = DataLoader(ae_trainset, batch_size = ae_batch_size, shuffle=True)

    for epoch in range(ae_epochs):

        #모델은 마지막 epoch만 저장
        enc_name = f'enc_{ae_epochs}.pth'
        dec_name = f'dec_{ae_epochs}.pth'

        mse_loss = 0.0

        enc.train()
        dec.train()

        for x in ae_trainloader:
            enc_optim.zero_grad()
            dec_optim.zero_grad()

            x = x.to(device)

            z = enc(x)
            x_hat = dec(z)

            mse = criterion(x, x_hat)

            mse.backward()

            enc_optim.step()
            dec_optim.step()

            mse_loss +=mse.item() * x.size(0)

        mse_loss = mse_loss / len(ae_trainloader)

        print(f'AE Epoch : {epoch+1}   mse_loss : {mse_loss:.3f}')

        if epoch + 1 == ae_epochs :
            torch.save(enc.state_dict(), os.path.join(model_path,enc_name))
            torch.save(dec.state_dict(), os.path.join(model_path,dec_name))

def Deep_train(Tr_x, Tr_y, enc, dec, learing_rate, epochs, deep_batch_size, model_path):
    Tr_x = np.concatenate([Tr_x[0], Tr_x[1], Tr_x[2]])
    Tr_y = np.concatenate([Tr_y[0], Tr_y[1], Tr_y[2]])

    trainset = Deep_Custom_data(Tr_x,Tr_y)
    train_loader = DataLoader(trainset, batch_size=deep_batch_size, shuffle=True)

    criterion = nn.MSELoss()
    criterion = criterion.to(device)

    enc_optim = torch.optim.Adam(enc.parameters(), lr=learing_rate)
    dec_optim = torch.optim.Adam(dec.parameters(), lr=learing_rate)

    enc_schedul = optim.lr_scheduler.CosineAnnealingLR(enc_optim, T_max=50, eta_min=0)
    dec_schedul = optim.lr_scheduler.CosineAnnealingLR(dec_optim, T_max=50, eta_min=0)

    # enc_optim = torch.optim.Adam(encoder.parameters(), lr=learing_rate, betas=(0.5, 0.999))
    # dec_optim = torch.optim.Adam(decoder.parameters(), lr=learing_rate, betas=(0.5, 0.999))

    for epoch in range(epochs):
        sum_loss = 0.0
        mse_loss = 0.0
        mse2_loss = 0.0

        # train for one epoch -- set nets to train mode
        enc.train()
        dec.train()

        for x, y in train_loader:
            enc.zero_grad()  # zero_grad() : backpro 하기전에 gradients를 다시 zero로 setting
            dec.zero_grad()
            x, y = x.to(device), y.to(device)  # x_shape = (batch,1,signal_len,1)
            y_numpy = y.detach().cpu().numpy()

            '#1 Recon.Loss ---------------------------------------------------------------------------------------------'

            z = enc(x)
            x_hat = dec(z)

            mse = criterion(x_hat, x)

            '#2 Shuffle Recon.Loss -------------------------------------------------------------------------------------'

            # 2-1  : 0~6(정상과 이상 모두 포함)까지의 label 중 한개 랜덤 선택
            random_label = np.random.choice(7, 1)
            x_choice = Tr_x[Tr_y == random_label]
            y_choice = Tr_y[Tr_y == random_label]

            # 2-2
            x_chocie_len = len(x_choice)
            sample_size = min(x_chocie_len, deep_batch_size)
            shuffle = np.random.choice(list(range(len(x_choice))), sample_size, replace=False).astype(
                int)  # replace=False -> 비복원추출

            x_sample = x_choice[shuffle]  # x_chocie 최대 batch_size까지만 순서 섞어서 추출
            y_sample = y_choice[shuffle]  # y_chocie 최대 batch_size까지만 순서 섞어서 추출

            x_sample_len = len(x_sample)

            x_sample_minus = np.arange(1, x_sample_len)
            change_order = np.append(x_sample_minus, 0)

            # x_sample_new -> x_sample에서 순서를 한 개씩 민 거, loss 계산용으로 encoder에 들어가기 전에 따로 만들어 둔 것
            x_sample_new = (x_sample[[change_order], :])
            x_sample_new = x_sample_new.reshape(x_sample_new.shape[1], x_sample_new.shape[0], x_sample_new.shape[2], 1)

            x_sample_new = torch.Tensor(x_sample_new)
            x_sample_new = x_sample_new.to(device)

            # encode xclass to feature space
            x_sample = torch.Tensor(x_sample)
            x_sample = x_sample.to(device)
            x_sample = x_sample.reshape(x_sample.shape[0], 1, x_sample.shape[1], 1)
            x_sample = enc(x_sample)
            # print('xclass ',xclass.shape)

            x_sample = x_sample.detach().cpu().numpy()  # detach = torch에서는 tensor 연산을 모두 기록하고 하는데 연산 기록으로부터 분리한 tensor을 반환하는 method

            z_sample_new = (x_sample[[change_order], :])  # x_sample을 encoder 후 z를 순서 바꿈
            z_sample_new = np.squeeze(z_sample_new)

            z_sample_new = torch.Tensor(z_sample_new)
            z_sample_new = z_sample_new.to(device)

            x_sample_hat = dec(z_sample_new)

            mse2 = criterion(x_sample_hat, x_sample_new)  # 순서

            comb_loss = mse2 + mse
            comb_loss.backward()

            enc_optim.step()
            dec_optim.step()

            sum_loss += comb_loss.item() * x.size(0)
            mse_loss += mse.item() * x.size(0)
            mse2_loss += mse2.item() * x.size(0)

        enc_schedul.step()
        dec_schedul.step()

        sum_loss = sum_loss / len(train_loader)
        mse_loss = mse_loss / len(train_loader)
        mse2_loss = mse2_loss / len(train_loader)

        if epoch % 5 == 0:
            print('Epoch: {}  Sum Loss: {:.3f}  mse loss: {:.3f}  mse2 loss: {:.3f}'
                  .format(epoch, sum_loss, mse_loss,mse2_loss))

    # model 저장
    torch.save(enc.state_dict(), os.path.join(model_path, f'enc_{epochs}.pth'))
    torch.save(dec.state_dict(), os.path.join(model_path, f'dec_{epochs}.pth'))

# shuffle recon만
def Deep_train_2(Tr_x, Tr_y, enc, dec, learing_rate, epochs, deep_batch_size, model_path):
    Tr_x = np.concatenate([Tr_x[0], Tr_x[1], Tr_x[2]])
    Tr_y = np.concatenate([Tr_y[0], Tr_y[1], Tr_y[2]])

    trainset = Deep_Custom_data(Tr_x,Tr_y)
    train_loader = DataLoader(trainset, batch_size=deep_batch_size, shuffle=True)

    criterion = nn.MSELoss()
    criterion = criterion.to(device)

    enc_optim = torch.optim.Adam(enc.parameters(), lr=learing_rate)
    dec_optim = torch.optim.Adam(dec.parameters(), lr=learing_rate)

    # enc_optim = torch.optim.Adam(encoder.parameters(), lr=learing_rate, betas=(0.5, 0.999))
    # dec_optim = torch.optim.Adam(decoder.parameters(), lr=learing_rate, betas=(0.5, 0.999))

    for epoch in range(epochs):

        mse2_loss = 0.0

        # train for one epoch -- set nets to train mode
        enc.train()
        dec.train()

        for x, y in train_loader:
            enc.zero_grad()  # zero_grad() : backpro 하기전에 gradients를 다시 zero로 setting
            dec.zero_grad()
            x, y = x.to(device), y.to(device)  # x_shape = (batch,1,signal_len,1)
            y_numpy = y.detach().cpu().numpy()

            '#1 Shuffle Recon.Loss -------------------------------------------------------------------------------------'

            # 2-1  : 0~6(정상과 이상 모두 포함)까지의 label 중 한개 랜덤 선택
            random_label = np.random.choice(7, 1)
            x_choice = Tr_x[Tr_y == random_label]
            y_choice = Tr_y[Tr_y == random_label]

            # 2-2
            x_chocie_len = len(x_choice)
            sample_size = min(x_chocie_len, deep_batch_size)
            shuffle = np.random.choice(list(range(len(x_choice))), sample_size, replace=False).astype(
                int)  # replace=False -> 비복원추출

            x_sample = x_choice[shuffle]  # x_chocie 최대 batch_size까지만 순서 섞어서 추출
            y_sample = y_choice[shuffle]  # y_chocie 최대 batch_size까지만 순서 섞어서 추출

            x_sample_len = len(x_sample)

            x_sample_minus = np.arange(1, x_sample_len)
            change_order = np.append(x_sample_minus, 0)

            # x_sample_new -> x_sample에서 순서를 한 개씩 민 거, loss 계산용으로 encoder에 들어가기 전에 따로 만들어 둔 것
            x_sample_new = (x_sample[[change_order], :])
            x_sample_new = x_sample_new.reshape(x_sample_new.shape[1], x_sample_new.shape[0], x_sample_new.shape[2], 1)

            x_sample_new = torch.Tensor(x_sample_new)
            x_sample_new = x_sample_new.to(device)

            # encode xclass to feature space
            x_sample = torch.Tensor(x_sample)
            x_sample = x_sample.to(device)
            x_sample = x_sample.reshape(x_sample.shape[0], 1, x_sample.shape[1], 1)
            x_sample = enc(x_sample)
            # print('xclass ',xclass.shape)

            x_sample = x_sample.detach().cpu().numpy()  # detach = torch에서는 tensor 연산을 모두 기록하고 하는데 연산 기록으로부터 분리한 tensor을 반환하는 method

            z_sample_new = (x_sample[[change_order], :])  # x_sample을 encoder 후 z를 순서 바꿈
            z_sample_new = np.squeeze(z_sample_new)

            z_sample_new = torch.Tensor(z_sample_new)
            z_sample_new = z_sample_new.to(device)

            x_sample_hat = dec(z_sample_new)

            mse2 = criterion(x_sample_hat, x_sample_new)  # 순서

            mse2.backward()

            enc_optim.step()
            dec_optim.step()

            mse2_loss += mse2.item() * x.size(0)

        mse2_loss = mse2_loss / len(train_loader)

        if epoch % 5 == 0:
            print(
                'Epoch: {}  mse2 loss: {:.3f}'.format(epoch,mse2_loss))

    # model 저장
    torch.save(enc.state_dict(), os.path.join(model_path, f'enc_{epochs}.pth'))
    torch.save(dec.state_dict(), os.path.join(model_path, f'dec_{epochs}.pth'))

    # torch.save(encoder.state_dict(), 'C:/Users/com/Desktop/pytorch/model/save/weak_imbalance/DeepSMOTE/signal/encoder/bal_enc_{}.pth'.format(epoch))
    # torch.save(decoder.state_dict(), 'C:/Users/com/Desktop/pytorch/model/save/weak_imbalance/DeepSMOTE/signal/decoder/bal_dec_{}.pth'.format(epoch))

def Deep_MoCo_end_to_end_(Tr_x, Tr_y, query, key, enc, dec, model_k, device,K, lr_, epochs, bath_size, model_path,temp=0.07):
    Tr_x = np.concatenate([Tr_x[0], Tr_x[1], Tr_x[2]])
    Tr_y = np.concatenate([Tr_y[0], Tr_y[1], Tr_y[2]])

    trainset = End_to_end_custom_data(Tr_x,query,key,Tr_y)
    trainloader = DataLoader(trainset, batch_size=bath_size, shuffle=True)

    criterion = nn.MSELoss()
    criterion = criterion.to(device)

    enc_optim = torch.optim.Adam(enc.parameters(), lr=lr_)
    dec_optim = torch.optim.Adam(dec.parameters(), lr=lr_)

    queue = etd_initialize_queue(model_k, device, trainloader, K)

    # enc_optim = torch.optim.Adam(encoder.parameters(), lr=learing_rate, betas=(0.5, 0.999))
    # dec_optim = torch.optim.Adam(decoder.parameters(), lr=learing_rate, betas=(0.5, 0.999))

    for epoch in range(epochs):
        sum_loss = 0.0
        mse_loss = 0.0
        mse2_loss = 0.0
        InfoNCE_loss = 0.0

        # train for one epoch -- set nets to train mode
        enc.train()
        dec.train()

        for data, y in trainloader:
            enc.zero_grad()  # zero_grad() : backpro 하기전에 gradients를 다시 zero로 setting
            dec.zero_grad()

            '#1 MoCo(InfoNCE).Loss -------------------------------------------------------------------------------------'
            x_q = data[1]
            x_k = data[2]

            x_q, x_k = x_q.to(device), x_k.to(device)
            q = enc(x_q)
            k = model_k(x_k)
            k = k.detach()

            N = data[0].shape[0]
            K = queue.shape[0]
            l_pos = torch.bmm(q.view(N, 1, -1), k.view(N, -1, 1))
            l_neg = torch.mm(q.view(N, -1), queue.T.view(-1, K))

            logits = torch.cat([l_pos.view(N, 1), l_neg], dim=1)

            labels = torch.zeros(N, dtype=torch.long)
            labels = labels.to(device)

            'moco loss 정의'
            cross_entropy_loss = nn.CrossEntropyLoss()
            InfoNCE = cross_entropy_loss(logits / temp, labels)

            '#2 Recon.Loss ---------------------------------------------------------------------------------------------'

            x = data[0].to(device)               # x_shape = (batch,1,signal_len,1)

            z = enc(x)
            x_hat = dec(z)

            mse = criterion(x_hat, x)

            '#3 Shuffle Recon.Loss -------------------------------------------------------------------------------------'

            # 2-1  : 0~6(정상과 이상 모두 포함)까지의 label 중 한개 랜덤 선택
            random_label = np.random.choice(7, 1)
            x_choice = Tr_x[Tr_y == random_label]
            y_choice = Tr_y[Tr_y == random_label]

            # 2-2
            x_chocie_len = len(x_choice)
            sample_size = min(x_chocie_len, bath_size)
            shuffle = np.random.choice(list(range(len(x_choice))), sample_size, replace=False).astype(int)  # replace=False -> 비복원추출

            x_sample = x_choice[shuffle]  # x_chocie 최대 batch_size까지만 순서 섞어서 추출
            y_sample = y_choice[shuffle]  # y_chocie 최대 batch_size까지만 순서 섞어서 추출

            x_sample_len = len(x_sample)

            x_sample_minus = np.arange(1, x_sample_len)
            change_order = np.append(x_sample_minus, 0)

            # x_sample_new -> x_sample에서 순서를 한 개씩 민 거, loss 계산용으로 encoder에 들어가기 전에 따로 만들어 둔 것
            x_sample_new = (x_sample[[change_order], :])
            x_sample_new = x_sample_new.reshape(x_sample_new.shape[1], x_sample_new.shape[0], x_sample_new.shape[2], 1)

            x_sample_new = torch.Tensor(x_sample_new)
            x_sample_new = x_sample_new.to(device)

            # encode xclass to feature space
            x_sample = torch.Tensor(x_sample)
            x_sample = x_sample.to(device)
            x_sample = x_sample.reshape(x_sample.shape[0], 1, x_sample.shape[1], 1)
            x_sample = enc(x_sample)
            # print('xclass ',xclass.shape)

            x_sample = x_sample.detach().cpu().numpy()    # detach = torch에서는 tensor 연산을 모두 기록하고 하는데 연산 기록으로부터 분리한 tensor을 반환하는 method

            z_sample_new = (x_sample[[change_order], :])  # x_sample을 encoder 후 z를 순서 바꿈
            z_sample_new = np.squeeze(z_sample_new)

            z_sample_new = torch.Tensor(z_sample_new)
            z_sample_new = z_sample_new.to(device)

            x_sample_hat = dec(z_sample_new)

            mse2 = criterion(x_sample_hat, x_sample_new)  # 순서

            comb_loss = mse + mse2 + InfoNCE
            comb_loss.backward()

            enc_optim.step()
            dec_optim.step()

            sum_loss += comb_loss.item() * data[0].size(0)
            mse_loss += mse.item() * data[0].size(0)
            mse2_loss += mse2.item() * data[0].size(0)
            InfoNCE_loss += InfoNCE.item() * data[0].size(0)

            momentum_update_M(enc, model_k)

            queue = queue_data(queue, k)
            queue = dequeue_data(queue, K)

        sum_loss = sum_loss / len(trainloader)
        mse_loss = mse_loss / len(trainloader)
        mse2_loss = mse2_loss / len(trainloader)
        InfoNCE_loss = InfoNCE_loss / len(trainloader)

        # if epoch % 5 == 0:
        print(f'Epoch : {epoch+1} Sum_loss : {sum_loss:.4f} '
              f'MSE : {mse_loss:.4f} MSE2 : {mse2_loss:.4f} InfoNCE :{InfoNCE_loss:.4f}')

    # model 저장
    torch.save(enc.state_dict(), os.path.join(model_path, f'enc_{epochs}.pth'))
    torch.save(dec.state_dict(), os.path.join(model_path, f'dec_{epochs}.pth'))

    # torch.save(encoder.state_dict(), 'C:/Users/com/Desktop/pytorch/model/save/weak_imbalance/DeepSMOTE/signal/encoder/bal_enc_{}.pth'.format(epoch))
    # torch.save(decoder.state_dict(), 'C:/Users/com/Desktop/pytorch/model/save/weak_imbalance/DeepSMOTE/signal/decoder/bal_dec_{}.pth'.format(epoch))


'# Latent figure 확인'
def show(test_set, targets, ret):
    target_ids = range(len(set(targets)))

    colors = ['r', 'g', 'b', 'c', 'm', 'y', 'k']

    plt.figure(figsize=(12, 10),dpi=200)

    ax = plt.subplot(aspect='equal')
    for label in set(targets):
        idx = np.where(np.array(targets) == label)[0]
        plt.scatter(ret[idx, 0], ret[idx, 1], c=colors[label], label=label, s=10,alpha = 0.7)

    plt.legend()
    # plt.ioff()
    # plt.show()
def latent(exper_num,te_x,te_y,model_q,model_path,model_,plt_dir,plt_):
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

'# Generate data'
def Oversamp(enc,dec,train_x,train_y,enc_type,dec_type,generated_num,k):

    train_x = np.concatenate([train_x[0],train_x[1],train_x[2]])
    train_x = train_x.reshape(train_x.shape[0],1,-1,1)

    train_y = np.concatenate([train_y[0],train_y[1],train_y[2]])

    #모델 경로 설정
    model_path = '/model/save/moco'

    enc_path = os.path.join(model_path, enc_type)
    dec_path = os.path.join(model_path, dec_type)

    #모델의 가중치만 가져오기
    enc.load_state_dict(torch.load(enc_path), strict=False)
    dec.load_state_dict(torch.load(dec_path), strict=False)

    enc.eval()
    dec.eval()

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
            xclass, yclass = Deep.Get_minor_class(train_x,train_y,i)
            xclass = torch.Tensor(xclass)
            xclass = xclass.to(device)
            xclass = enc(xclass)
            xclass = xclass.detach().cpu().numpy()

            # n = (label_num[0] - label_num[i]) # 생성된 샘플 데이터와 원본 데이터를 합산한 데이터의 개수를 원본 major 갯수에 동일하게 하기 위해서
            n = generated_num #생성할 데이터 갯수

            xsamp, ysamp = Deep.G_SM1(xclass, yclass,k, n, i)
            ysamp = np.array(ysamp)

            '''to generate samples'''
            xsamp = torch.Tensor(xsamp)
            xsamp = xsamp.to(device)
            # xsamp = xsamp.view(xsamp.size()[0], xsamp.size()[1], 1, 1)
            # print(xsamp.size()) #torch.Size([10, 600, 1, 1])
            ximg = dec(xsamp)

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
def Oversamp_z(enc,train_x,train_y,enc_type,generated_num,k):

    '#기존 - 23.12.12'
    # train_x = np.concatenate([train_x[1],train_x[2]])
    # train_x = train_x.reshape(train_x.shape[0],1,-1,1)
    #
    # train_y = np.concatenate([train_y[1],train_y[2]])
    #
    '#수정 - 23.12.12'
    train_x = np.concatenate([train_x[0],train_x[1],train_x[2]])
    train_x = train_x.reshape(train_x.shape[0],1,-1,1)

    train_y = np.concatenate([train_y[0],train_y[1],train_y[2]])

    #모델 경로 설정
    model_path = '/model/save/moco'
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
            xclass, yclass = Deep.Get_minor_class(train_x,train_y,i)
            xclass = torch.Tensor(xclass)
            xclass = xclass.to(device)
            xclass = enc(xclass)
            xclass = xclass.detach().cpu().numpy()

            n = generated_num   # 생성할 데이터 갯수

            xsamp, ysamp = Deep.G_SM1(xclass, yclass, k, n, i)
            ysamp = np.array(ysamp)

            generated_x.append(xsamp)
            generated_y.append(ysamp)

    total_generated_x = np.vstack(generated_x)
    total_generated_y = np.hstack(generated_y)

    total_generated_x = total_generated_x.reshape(total_generated_x.shape[0], -1)

    return total_generated_x,total_generated_y


def Tr_z(tr_x, enc, enc_type):
    tr_x = np.concatenate([tr_x[0], tr_x[1], tr_x[2]])
    tr_x = tr_x.reshape(tr_x.shape[0], 1, -1, 1)

    total_tr_x = [tr_x[:800],tr_x[800:800*2],tr_x[800*2:800*3],tr_x[800*3:800*4],tr_x[800*4:]]

    total_tr_z =[]

    model_path = '/model/save/moco'
    enc_path = os.path.join(model_path, enc_type)

    # 모델의 가중치만 가져오기
    enc.load_state_dict(torch.load(enc_path), strict=False)

    enc.eval()

    with torch.no_grad():
        for i in total_tr_x:
            x = torch.Tensor(i)
            x = x.to(device)
            tr_z = enc(x)
            tr_z = tr_z.detach().cpu().numpy()
            total_tr_z.append(tr_z)

    total_tr_z_2 = np.vstack([total_tr_z[0],total_tr_z[1],total_tr_z[2],total_tr_z[3],total_tr_z[4]])

    return total_tr_z_2
def Te_z(te_x, enc, enc_type):

    te_x = te_x.reshape(te_x.shape[0], 1, -1, 1)

    model_path = '/model/save/moco'
    enc_path = os.path.join(model_path, enc_type)

    # 모델의 가중치만 가져오기
    enc.load_state_dict(torch.load(enc_path), strict=False)

    enc.eval()

    total_te_x = [te_x[:700],te_x[700:700*2],te_x[700*2:]]

    total_te_z = []

    with torch.no_grad():
        for i in total_te_x:
            te_x = torch.Tensor(i)
            te_x = te_x.to(device)
            te_z = enc(te_x)
            te_z = te_z.detach().cpu().numpy()
            total_te_z.append(te_z)

    total_te_z_2 = np.vstack([total_te_z[0],total_te_z[1],total_te_z[2]])

    return total_te_z_2


'# =============================================================================================='
# def Sampling(mj_num,mi_num):
#     Tr, Te_x, Te_y = Data_load(mj_num, mi_num)
#     query, key = Augmentation(Tr[0], Tr[1], Tr[2], std_ratio=0.2)
#
#     return query, key
#
# def Queue():






