import Methodology.MoCo.Simulator.utils as util
import Methodology.MoCo.Simulator.models as model
import os
import torch
import torch.nn as nn
import torch.optim as optim
import time
import numpy as np
import torch.nn.functional as F
from torch.utils.data import Dataset,DataLoader
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix,f1_score,roc_auc_score
from sklearn.metrics import roc_curve, auc, roc_auc_score
from sklearn.naive_bayes import GaussianNB
from sklearn.multiclass import OneVsRestClassifier

class Custom_data(Dataset):
    def __init__(self,aug_1,aug_2):
        self.x_len = aug_1.shape[0]

        self.aug_1 = aug_1.reshape(-1,1,10240,1)           # batch size, 채널 수, 가로,높이
        self.aug_1 = torch.FloatTensor(self.aug_1)         # FloatTensor = 32비트의 부동 소수점 꼴의 텐서 자료형

        self.aug_2 = aug_2.reshape(-1,1,10240,1)
        self.aug_2 = torch.FloatTensor(self.aug_2)

    def __getitem__(self, index):
        x_ =  [self.aug_1[index], self.aug_2[index]]
        return x_

    def __len__(self):
        return self.x_len

# Cls = Classifier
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


# for MoCo_train
def enqueue_data(data, k):
    return torch.cat([data, k], dim=0)

def dequeue_data(data, K):
    if len(data) > K:
        return data[-K:]
    else:
        return data
def initialize_queue(model_k, device, train_loader, K):
    queue = torch.zeros((0, 100), dtype=torch.float)        # queue_size = (0, latent_size)
    queue = queue.to(device)

    '#기존 버전'
    # # for data in (train_loader):
    #     x_k = data[1]
    #     x_k = x_k.to(device)
    #     k = model_k(x_k)
    #     k = k.detach()
    #     queue = queue_data(queue, k)
    #     queue = dequeue_data(queue, K)

    '#수정 버전'
    for idx, data in enumerate(train_loader):
        if idx >= 1:
            x_k = data[1]  #data[1] = key / data[0] = query
            x_k = x_k.to(device)
            k = model_k(x_k)
            k = k.detach()
            queue = enqueue_data(queue, k)
            queue = dequeue_data(queue, K)

    return queue # moment 값에 따른 각 모델 파라미터 값 업데이트

def momentum_update_M(model_q, model_k, M):
    param_k = model_k.state_dict()
    param_q = model_q.named_parameters()
    for n, q in param_q:
        if n in param_k:
            param_k[n].data.copy_(M * param_k[n].data + (1 - M) * q.data)
    model_k.load_state_dict(param_k)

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

            #이거 해보기
            # k_updated = model_k(x_k)  # 업데이트된 Momentum Encoder로 Key 벡터 생성
            # k_updated = k_updated.detach()
            # queue = enqueue_data(queue, k_updated)

            queue = enqueue_data(queue, k)
            queue = dequeue_data(queue,K)

        scheduler.step()    # scheduler는 epoch마다 step!

        total_loss /= len(trainloader)

        print(f'MoCo Epoch : {epoch+1}  Loss : {total_loss:.3f}')

        train_end_time = time.time() - train_start_time
        # print('MoCo 1회 train에 소요된 시간 ... : {:.2f}'.format(train_end_time))

    torch.save(model_q.state_dict(), os.path.join(model_path, moco_name))

def Pre_recall_f1(train_loader, device, test_loader, cls_model, learning_rate, epochs):

    # Train -----------------------------------------------------------------------------------------------------------
    loss_ = []
    n = len(train_loader)
    optimizer = optim.Adam(cls_model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(epochs):
        running_loss = 0.0

        for data in train_loader:
            inputs, labels = data[0].to(device), data[1].to(device)
            optimizer.zero_grad()
            outputs = cls_model(inputs)
            # loss = criterion(outputs, labels.squeeze(dim=-1)) #squeeze = 차원이 1인건 없앰
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        loss_.append(running_loss / n)

        print('[%d] Lincls loss: %.3f' % (epoch + 1, running_loss / len(train_loader)))

    # plt.plot(loss_)
    # plt.title('Training loss')
    # plt.xlabel('epoch')
    # plt.show()

    # Eval ------------------------------------------------------------------------------------------------------------

    Y = []
    Pred_Y = []

    with torch.no_grad():
        cls_model.eval()
        for data in test_loader:
            x, y = data[0].to(device), data[1].to(device)
            Y.append(y)
            outputs = cls_model(x)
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

    return confusion, precision_ma, recall_ma, f1_ma
def AUROC(x_train, y_train, x_test, y_test):
    clf = OneVsRestClassifier(GaussianNB())

    '# Train -----------------------------------------------------------------------------------------------------------'
    clf.fit(x_train, y_train)

    '# Test -----------------------------------------------------------------------------------------------------------'
    ## y_test to one_hot_vector

    # Only 0th data
    label = y_test[0]

    one_hot_vector = np.zeros(7)
    one_hot_vector[label] = 1

    sum_numpy = one_hot_vector

    # Data after 1st
    for i in range(len(y_test) - 1):
        label = y_test[i + 1]

        one_hot_vector = np.zeros(7)
        one_hot_vector[label] = 1

        sum_numpy = np.concatenate((sum_numpy, one_hot_vector), axis=0)

    y_test_onehotvector = sum_numpy.reshape(-1, 7)

    y_score = clf.predict_proba(x_test)

    auroc = roc_auc_score(y_test_onehotvector, y_score, multi_class='ovr')
    auroc = round(auroc, 2)

    print("AUROC_score: ", auroc)

    return auroc
