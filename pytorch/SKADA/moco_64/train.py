import collections
import time
import os
import torch
import torch.nn as nn
import copy
from torch.utils.data import TensorDataset
import numpy as np
import torch.optim as optim
from torch.utils.data import Dataset,DataLoader
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix,f1_score,roc_auc_score
from scipy.signal import savgol_filter


class Custom_data(Dataset):
    def __init__(self,x_q,x_k):
        self.x_len = x_q.shape[0]

        self.x_q = x_q.reshape(-1,17,64,1)
        self.x_q = torch.FloatTensor(self.x_q)         # FloatTensor = 32비트의 부동 소수점 꼴의 텐서 자료형

        self.x_k = x_k.reshape(-1,17,64,1)
        self.x_k = torch.FloatTensor(self.x_k)         # FloatTensor = 32비트의 부동 소수점 꼴의 텐서 자료형

    def __getitem__(self, index):
        x_ =  [self.x_q[index], self.x_k[index]]
        return x_

    def __len__(self):
        return self.x_len


class Test_Cls_Custom_data(Dataset):
    def __init__(self,x_data):
        self.x_data = x_data
        self.len = self.x_data.shape[0]
        self.x_data = torch.FloatTensor(self.x_data)  # FloatTensor = 32비트의 부동 소수점 꼴의 텐서 자료형

    def __getitem__(self, index):                       # __getitem__ : 인스턴스 인덱스 접근 method
        return self.x_data[index]

    def __len__(self):                                  # __len__(self) : 인스턴스의 리스트 길이를 반환하는 함수
        return self.len

class Cls_custom_data(Dataset):
    def __init__(self,x_data, y_data):
        self.x_data = torch.FloatTensor(x_data)         # FloatTensor = 32비트의 부동 소수점 꼴의 텐서 자료형
        self.x_data = self.x_data
        self.y_data = torch.LongTensor(y_data)          # LongTensor = 64비트의 부호 있는 정수 꼴의 텐서 자료형
        self.len = self.y_data.shape[0]

    def __getitem__(self, index):                       # __getitem__ : 인스턴스 인덱스 접근 method
        return self.x_data[index],self.y_data[index]

    def __len__(self):                                  # __len__(self) : 인스턴스의 리스트 길이를 반환하는 함수
        return self.len

def Augmentation(raw_signal, std_ratio):
    query = []
    key = []

    noise_signals = []
    smoothing_singals = []

    for sig_idx in range(len(raw_signal)):
        raw_sig = raw_signal[sig_idx]

        # 노이즈의 표준 편차 계산
        std = std_ratio

        # 신호의 길이와 채널 수 가져오기
        signal_len, num_channels = raw_sig.shape  # raw_sig가 (길이, 채널) 형태의 2D 배열이어야 함
        signal_noise = np.zeros((signal_len, num_channels), dtype=np.float)

        # 각 시간점에 대해 노이즈 추가
        for i in range(signal_len):
            make_noise = np.random.randn(num_channels)  # 모든 채널에 대한 노이즈 생성
            set_noise = std * make_noise
            signal_noise[i, :] = raw_sig[i, :] + set_noise  # 각 시간점의 모든 채널에 노이즈 추가

        # Savitzky-Golay 필터를 적용하여 스무딩 처리
        signal_smoothing = savgol_filter(raw_sig, 5, 3, axis=0)  # 올바른 축을 따라 필터 적용

        # 노이즈 신호와 스무딩 신호를 각각 리스트에 추가
        noise_signals.append(signal_noise)
        smoothing_singals.append(signal_smoothing)

    # 리스트를 numpy 배열로 변환
    key = np.array(noise_signals)
    query = np.array(smoothing_singals)

def Augmentation_2(raw_signal, std_ratio):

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

def queue_data(data, k):
    return torch.cat([data, k], dim=0)
def dequeue_data(data, K):
    if len(data) > K:
        return data[-K:]
    else:
        return data
def initialize_queue(model_k, device, train_loader, K):
    queue = torch.zeros((0, 128), dtype=torch.float)        #queue_size = (0, latent_size)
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
def momentum_update_M(model_q, model_k , beta=0.999):
    param_k = model_k.state_dict()
    param_q = model_q.named_parameters()
    for n, q in param_q:
        if n in param_k:
            param_k[n].data.copy_(beta * param_k[n].data + (1 - beta) * q.data)
    model_k.load_state_dict(param_k)

def MoCo_train(query, key, model_q, model_k,device,K, moco_batchsize, moco_lr, moco_epoch,temp=0.07,):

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

            momentum_update_M(model_q, model_k)

            queue = queue_data(queue, k)
            queue = dequeue_data(queue,K)

        scheduler.step()    #scheduler는 epoch마다 step!

        total_loss /= len(trainloader)

        print(f'MoCo Epoch : {epoch+1}  Loss : {total_loss:.3f}')


        train_end_time = time.time() - train_start_time
        # print('MoCo 1회 train에 소요된 시간 ... : {:.2f}'.format(train_end_time))

    trained_q = copy.deepcopy(model_q.state_dict())

    return trained_q
def Pre_recall_f1(train_loader, test_loader, model, device, learning_rate, epochs):

    # Train -----------------------------------------------------------------------------------------------------------
    loss_ = []
    n = len(train_loader)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(epochs):
        running_loss = 0.0

        for data in train_loader:
            inputs, labels = data[0].to(device), data[1].to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            # loss = criterion(outputs, labels.squeeze(dim=-1)) #squeeze = 차원이 1인건 없앰
            loss = criterion(outputs, labels)  # CIFAR10용
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        loss_.append(running_loss / n)

        print('[%d] Lincls loss: %.3f' % (epoch + 1, running_loss / len(train_loader)))

    # plt.plot(loss_)
    # plt.title('Training loss')
    # plt.xlabel('epoch')
    # plt.show()

    trained_cls = copy.deepcopy(model.state_dict())

    # Eval ------------------------------------------------------------------------------------------------------------

    Y = []
    Pred_Y = []

    with torch.no_grad():
        model.eval()
        for data in test_loader:
            x, y = data[0].to(device), data[1].to(device)
            Y.append(y)
            outputs = model(x)
            pred_y = outputs.max(1, keepdim=True)[1]  # torch.max() -> 최대값과 최대값의 위치반환
            Pred_Y.append(pred_y)

    for i in range(len(Y)):
        Y[i] = Y[i].detach().cpu().numpy().reshape(-1)

    for i in range(len(Pred_Y)):
        Pred_Y[i] = Pred_Y[i].detach().cpu().numpy().reshape(-1)

    Pred_Y = np.concatenate(Pred_Y)
    Y = np.concatenate(Y)
    confusion = confusion_matrix(Y, Pred_Y)
    accuracy = accuracy_score(Y, Pred_Y)

    precision_ma = precision_score(Y, Pred_Y, average='macro')
    recall_ma = recall_score(Y, Pred_Y, average='macro')
    f1_ma = f1_score(Y, Pred_Y, average='macro')

    precision_ma = round(precision_ma, 2)
    recall_ma = round(recall_ma, 2)
    f1_ma = round(f1_ma, 2)

    print('accuracy:%.2f, precision:%.2f, recall:%.2f, f1_score:%.2f' % (accuracy, precision_ma, recall_ma, f1_ma))

    return trained_cls,confusion,precision_ma, recall_ma, f1_ma



