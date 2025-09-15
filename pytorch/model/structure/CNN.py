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
import torch.nn.functional as F
import torchvision.transforms as transforms
from matplotlib import pyplot as plt
import random
import math
from torch.utils.data import Dataset,DataLoader,random_split
import load as Data_load
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix,f1_score,roc_auc_score
from torchsummary import summary
from sklearn.naive_bayes import GaussianNB
from sklearn.multiclass import OneVsRestClassifier
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
torch.cuda.empty_cache() #gpu 캐시 데이터 삭제 - gpu out-of-memory 해결

'## 파이토치 데이터 로더 ----------------------------------------------------------------------------------------------------'

#Dataloader에 올리기전 X Y 분할 역할
class Custom_data(Dataset):
    def __init__(self,x_data, y_data):
        self.x_data = torch.FloatTensor(x_data)         # FloatTensor = 32비트의 부동 소수점 꼴의 텐서 자료형
        self.x_data = self.x_data
        self.y_data = torch.LongTensor(y_data)          # LongTensor = 64비트의 부호 있는 정수 꼴의 텐서 자료형
        self.len = self.y_data.shape[0]

    def __getitem__(self, index):                       # __getitem__ : 인스턴스 인덱스 접근 method
        return self.x_data[index],self.y_data[index]

    def __len__(self):                                  # __len__(self) : 인스턴스의 리스트 길이를 반환하는 함수
        return self.len

class Custom_data_1024(Dataset):
    def __init__(self,x_data, y_data):
        self.x_data = x_data.reshape(-1,1,1024,1)
        self.x_data = torch.FloatTensor(self.x_data)         # FloatTensor = 32비트의 부동 소수점 꼴의 텐서 자료형
        self.y_data = torch.LongTensor(y_data)          # LongTensor = 64비트의 부호 있는 정수 꼴의 텐서 자료형
        self.len = self.y_data.shape[0]

    def __getitem__(self, index):                       # __getitem__ : 인스턴스 인덱스 접근 method
        return self.x_data[index],self.y_data[index]

    def __len__(self):                                  # __len__(self) : 인스턴스의 리스트 길이를 반환하는 함수
        return self.len

# Data_loader-> pytorch에서 데이터를 접근하기 위한 툴
def Data_loader(Train_X,Train_Y,Test_X,Test_Y,Tr_batch_size,Te_batch_size):
    # Train_X = Train_X.reshape(-1, 1, 128, 128) #(batch_size,channel,h,w)
    # Test_X = Test_X.reshape(-1, 1, 128, 128)

    trainset = Custom_data(Train_X, Train_Y)
    Train_loader = DataLoader(trainset, batch_size=Tr_batch_size, shuffle=True)

    testset = Custom_data(Test_X, Test_Y)
    Test_loader = DataLoader(testset, batch_size=Te_batch_size, shuffle=True)

    return trainset,testset,Train_loader,Test_loader

#1D_signal data loader
def OneD_Data_loader(Train_X,Train_Y,Test_X,Test_Y,Tr_batch_size,Te_batch_size,second):
    Train_X = Train_X.reshape(-1, 1, int(10240*second),1) #(batch_size,channel,h,w)
    Test_X = Test_X.reshape(-1, 1, int(10240*second),1)

    trainset = Custom_data(Train_X, Train_Y)
    Train_loader = DataLoader(trainset, batch_size=Tr_batch_size, shuffle=True)

    testset = Custom_data(Test_X, Test_Y)
    Test_loader = DataLoader(testset, batch_size=Te_batch_size, shuffle=True)

    return Train_loader,Test_loader
    # return Train_loader,Test_loader

#mnist 용
def TwoD_Data_loader(Train_X,Train_Y,Test_X,Test_Y,Tr_batch_size,Te_batch_size):
    Train_X = Train_X.reshape(-1, 1, 28,28) #(batch_size,channel,h,w)
    # Test_X = Test_X.reshape(-1, 1, 28,28)

    trainset = Custom_data(Train_X, Train_Y)
    Train_loader = DataLoader(trainset, batch_size=Tr_batch_size, shuffle=True)

    testset = Custom_data(Test_X, Test_Y)
    Test_loader = DataLoader(testset, batch_size=Te_batch_size, shuffle=True)

    return Train_loader,Test_loader

def OneD_Data_trainloader(Train_X,Train_Y,Tr_batch_size,second):
    Train_X = Train_X.reshape(-1, 1, int(10240 * second), 1)  # (batch_size,channel,h,w)

    trainset = Custom_data(Train_X, Train_Y)
    Train_loader = DataLoader(trainset, batch_size=Tr_batch_size, shuffle=True)

    return Train_loader

#mnist 용
def TwoD_trainloader(Train_X,Train_Y,Tr_batch_size):
    Train_X = Train_X.reshape(-1, 1, 28,28)  # (batch_size,channel,h,w)

    trainset = Custom_data(Train_X, Train_Y)
    Train_loader = DataLoader(trainset, batch_size=Tr_batch_size, shuffle=True)

    return Train_loader

'## 데이터 Train,Test split ----------------------------------------------------------------------------------------------'
def Data_split(Major_x, Major_y, Minor_x, Minor_y, mj_tr_size, mi_tr_size):
    major_train_x = Major_x[:mj_tr_size]
    major_test_x = Major_x[mj_tr_size:]

    major_train_y = Major_y[:mj_tr_size]
    major_test_y = Major_y[mj_tr_size:]

    index_x1 = []
    index_x2 = []
    index_x3 = []

    index_y1 = []
    index_y2 = []
    index_y3 = []

    for i in range(len(Minor_x)):
        if i //(len(Minor_x)/3) == 0:
            index_x1.append(Minor_x[i])

        elif i //(len(Minor_x)/3) == 1:
            index_x2.append(Minor_x[i])

        else:
            index_x3.append(Minor_x[i])

    index_x1 = np.array(index_x1)
    index_x2 = np.array(index_x2)
    index_x3 = np.array(index_x3)

    minor_all_x = []

    for i in range(len(index_x1)):
        minor_all = np.vstack((index_x1[i], index_x2[i] , index_x3[i])) # train,test 나누기 전
        minor_all_x.append(minor_all)

    minor_all_x = np.array(minor_all_x).reshape(-1,128,128)

    minor_train_x = minor_all_x[:mi_tr_size]
    minor_test_x = minor_all_x[mi_tr_size:]

    for i in range(len(Minor_y)):
        if i // (len(Minor_y) / 3) == 0:
            index_y1.append(Minor_y[i])

        elif i // (len(Minor_y) / 3) == 1:
            index_y2.append(Minor_y[i])

        else:
            index_y3.append(Minor_y[i])

    index_y1 = np.array(index_y1)
    index_y2 = np.array(index_y2)
    index_y3 = np.array(index_y3)

    minor_all_y = []

    for i in range(len(index_y1)):
        minor = np.hstack((index_y1[i], index_y2[i], index_y3[i]))  # train,test 나누기 전
        minor_all_y.append(minor)

    minor_all_y = np.array(minor_all_y).reshape(-1,1)

    minor_train_y = minor_all_y[:mi_tr_size]
    minor_test_y = minor_all_y[mi_tr_size:]

    train_x = np.concatenate((major_train_x, minor_train_x), axis=0)
    train_y = np.concatenate((major_train_y, minor_train_y), axis=0)

    test_x = np.concatenate((major_test_x, minor_test_x), axis=0)
    test_y = np.concatenate((major_test_y, minor_test_y), axis=0)

    return train_x, train_y, test_x, test_y

def One_all_data_split(Major_x, Major_y, S_Minor_x, S_Minor_y, W_Minor_x, W_Minor_y, mj_ratio, mi_ratio,second):
    mj_tr_size = int((len(Major_x) / 10) * mj_ratio)
    s_mi_tr_size = int(((len(S_Minor_x) / 10) * mi_ratio) / 3)
    w_mi_tr_size = int(((len(W_Minor_x) / 10) * mi_ratio) / 3)

    major_train_x = Major_x[:mj_tr_size]
    major_test_x = Major_x[mj_tr_size:]

    major_train_y = Major_y[:mj_tr_size]
    major_test_y = Major_y[mj_tr_size:]

    # strong
    index_x1 = []
    index_x2 = []
    index_x3 = []

    index_y1 = []
    index_y2 = []
    index_y3 = []

    for i in range(len(S_Minor_x)):
        if i // (len(S_Minor_x) / 3) == 0:
            index_x1.append(S_Minor_x[i])
        elif i // (len(S_Minor_x) / 3) == 1:
            index_x2.append(S_Minor_x[i])
        else:
            index_x3.append(S_Minor_x[i])

    index_x1 = np.array(index_x1)
    np.random.shuffle(index_x1)

    index_x2 = np.array(index_x2)
    np.random.shuffle(index_x2)

    index_x3 = np.array(index_x3)
    np.random.shuffle(index_x3)

    s_minor_all_x = []

    for i in range(len(index_x1)):
        s_minor_all = np.vstack(
            (index_x1[i], index_x2[i], index_x3[i]))  # train,test 나누기 전
        s_minor_all_x.append(s_minor_all)

    s_minor_all_x = np.array(s_minor_all_x).reshape(-1, int(10240 * second))

    s_minor_train_x = s_minor_all_x[:int(3 * s_mi_tr_size)]
    s_minor_test_x = s_minor_all_x[(3 * s_mi_tr_size):]

    # Y
    for i in range(len(S_Minor_y)):
        if i // (len(S_Minor_y) / 3) == 0:
            index_y1.append(S_Minor_y[i])

        elif i // (len(S_Minor_y) / 3) == 1:
            index_y2.append(S_Minor_y[i])
        else:
            index_y3.append(S_Minor_y[i])

    index_y1 = np.array(index_y1)
    index_y2 = np.array(index_y2)
    index_y3 = np.array(index_y3)

    s_minor_all_y = []

    for i in range(len(index_y1)):
        s_minor = np.hstack(
            (index_y1[i], index_y2[i], index_y3[i]))  # train,test 나누기 전
        s_minor_all_y.append(s_minor)

    s_minor_all_y = np.array(s_minor_all_y).reshape(-1)

    s_minor_train_y = s_minor_all_y[:(3 * s_mi_tr_size)].reshape(-1)
    s_minor_test_y = s_minor_all_y[(3 * s_mi_tr_size):].reshape(-1)

    # weak
    index_x1 = []
    index_x2 = []
    index_x3 = []

    index_y1 = []
    index_y2 = []
    index_y3 = []

    for i in range(len(W_Minor_x)):
        if i // (len(W_Minor_x) / 3) == 0:
            index_x1.append(W_Minor_x[i])
        elif i // (len(W_Minor_x) / 3) == 1:
            index_x2.append(W_Minor_x[i])
        else:
            index_x3.append(W_Minor_x[i])

    index_x1 = np.array(index_x1)
    np.random.shuffle(index_x1)

    index_x2 = np.array(index_x2)
    np.random.shuffle(index_x2)

    index_x3 = np.array(index_x3)
    np.random.shuffle(index_x3)

    w_minor_all_x = []

    for i in range(len(index_x1)):
        w_minor_all = np.vstack(
            (index_x1[i], index_x2[i], index_x3[i]))  # train,test 나누기 전
        w_minor_all_x.append(w_minor_all)

    w_minor_all_x = np.array(w_minor_all_x).reshape(-1, int(10240 * second))

    w_minor_train_x = w_minor_all_x[:3 * w_mi_tr_size]
    w_minor_test_x = w_minor_all_x[(3 * w_mi_tr_size):]

    # Y
    for i in range(len(W_Minor_y)):
        if i // (len(W_Minor_y) / 3) == 0:
            index_y1.append(W_Minor_y[i])

        elif i // (len(W_Minor_y) / 3) == 1:
            index_y2.append(W_Minor_y[i])
        else:
            index_y3.append(W_Minor_y[i])

    index_y1 = np.array(index_y1)
    index_y2 = np.array(index_y2)
    index_y3 = np.array(index_y3)

    w_minor_all_y = []

    for i in range(len(index_y1)):
        w_minor = np.hstack(
            (index_y1[i], index_y2[i], index_y3[i]))  # train,test 나누기 전
        w_minor_all_y.append(w_minor)

    w_minor_all_y = np.array(w_minor_all_y).reshape(-1)
    # w_minor_all_y = np.repeat(w_minor_all_y, int((1 /  0.5))).reshape(-1)  # 요소값 복사

    w_minor_train_y = w_minor_all_y[:(3 * w_mi_tr_size)].reshape(-1)
    w_minor_test_y = w_minor_all_y[(3 * w_mi_tr_size):].reshape(-1)

    # major(normal), minor(strong,weak) sum
    train_x = np.concatenate((major_train_x, s_minor_train_x, w_minor_train_x), axis=0)
    train_y = np.concatenate((major_train_y, s_minor_train_y, w_minor_train_y), axis=0)

    test_x = np.concatenate((major_test_x, s_minor_test_x, w_minor_test_x), axis=0)
    test_y = np.concatenate((major_test_y, s_minor_test_y, w_minor_test_y), axis=0)

    return train_x, train_y, test_x, test_y

#G -> generator에서 생성된 data split
def G_One_all_data_split(G_x, G_y,size,second):
    index_x1 = []
    index_x2 = []
    index_x3 = []
    index_x4 = []
    index_x5 = []
    index_x6 = []

    index_y1 = []
    index_y2 = []
    index_y3 = []
    index_y4 = []
    index_y5 = []
    index_y6 = []

    for i in range(len(G_x)):
        if i //(len(G_x)/6) == 0:
            index_x1.append(G_x[i])

        elif i //(len(G_x)/6) == 1:
            index_x2.append(G_x[i])

        elif i //(len(G_x)/6) == 2:
            index_x3.append(G_x[i])

        elif i //(len(G_x)/6) == 3:
            index_x4.append(G_x[i])

        elif i //(len(G_x)/6) == 4:
            index_x5.append(G_x[i])
        else:
            index_x6.append(G_x[i])

    index_x1 = np.array(index_x1)
    index_x2 = np.array(index_x2)
    index_x3 = np.array(index_x3)
    index_x4 = np.array(index_x4)
    index_x5 = np.array(index_x5)
    index_x6 = np.array(index_x6)

    minor_all_x = []

    for i in range(len(index_x1)):
        minor_all = np.vstack((index_x1[i],index_x2[i],index_x3[i],index_x4[i],index_x5[i],index_x6[i])) # train,test 나누기 전
        minor_all_x.append(minor_all)

    minor_all_x = np.array(minor_all_x).reshape(-1,int(10240*second))

    G_train_x = minor_all_x[:int(6*size)*int(size*(1 / second))]
    # G_test_x = minor_all_x[(6*50)*int(50*(1 / 1)):]

    #Y
    for i in range(len(G_y)):
        if i // (len(G_y) / 6) == 0:
            index_y1.append(G_y[i])

        elif i // (len(G_y) / 6) == 1:
            index_y2.append(G_y[i])

        elif i // (len(G_y) / 6) == 2:
            index_y3.append(G_y[i])

        elif i // (len(G_y) / 6) == 3:
            index_y4.append(G_y[i])

        elif i // (len(G_y) / 6) == 4:
            index_y5.append(G_y[i])
        else:
            index_y6.append(G_y[i])

    index_y1 = np.array(index_y1)
    index_y2 = np.array(index_y2)
    index_y3 = np.array(index_y3)
    index_y4 = np.array(index_y4)
    index_y5 = np.array(index_y5)
    index_y6 = np.array(index_y6)

    minor_all_y = []

    for i in range(len(index_y1)):
        minor = np.hstack((index_y1[i], index_y2[i], index_y3[i],index_y4[i],index_y5[i],index_y6[i]))  # train,test 나누기 전
        minor_all_y.append(minor)

    G_train_y = np.array(minor_all_y).reshape(-1)
    # minor_all_y = np.repeat(minor_all_y,int(50*(1 / second))).reshape(-1) #요소값 복사
    #
    # G_train_y = minor_all_y[:(6*size)*int(50*(1 / second))].reshape(-1)
    # G_test_y = minor_all_y[(6*size)*int(50*(1 / second)):].reshape(-1)

    return G_train_x, G_train_y


'## CNN 구조 --------------------------------------------------------------------------------------------------------------'

#2D
class Mnist_CNN(nn.Module):
    def __init__(self):
        super(Mnist_CNN,self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels=1,out_channels=16,kernel_size=4,stride=2,padding=1, bias=False),
            nn.ReLU(),
            nn.MaxPool2d(2,2),

            nn.Conv2d(16, 32, 4, 2, 1, bias=False),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(32, 64, 4, 2, 0, bias=False),
            nn.ReLU())

        self.classifier = nn.Sequential(
            # nn.Dropout(0.5),

            nn.Linear(64*3*3,128),
            nn.ReLU(),
            # nn.Dropout(0.5),

            nn.Linear(128,64),
            nn.ReLU(),

            nn.Linear(64,10))

    def forward(self,x):
        x=self.features(x)
        x=x.view(-1,64*3*3)
        x=self.classifier(x)

        return x

#1D - size 10240(1초)
class OneD_CNN_first(nn.Module):
    def __init__(self):
        super(OneD_CNN_first,self).__init__()
        self.features = nn.Sequential(

            # size 10240 -> 2560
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

            nn.Linear(40*512,128),
            nn.ReLU(),
            # nn.Dropout(0.5),

            nn.Linear(128,64),
            nn.ReLU(),

            nn.Linear(64,7))

    def forward(self,x):
        x=self.features(x)
        x=x.view(-1,40*512)
        x=self.classifier(x)

        return x

#1D - size 5120(0.5초)
class OneD_CNN_second(nn.Module):
    def __init__(self):
        super(One_CNN_second,self).__init__()
        self.features = nn.Sequential(
            #size 5120->2560
            nn.Conv2d(1, 16, (4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            nn.ReLU(),

            #size 2560->640
            nn.Conv2d(16,32,(4,1),stride=(2,1),padding=(1,0), bias=False),
            nn.ReLU(),
            nn.MaxPool2d(1,2),

            #size 640 ->160
            nn.Conv2d(32, 64, (4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            nn.ReLU(),
            nn.MaxPool2d(1, 2),

            #size 160 -> 40
            nn.Conv2d(64, 64,(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            nn.ReLU(),
            nn.MaxPool2d(1, 2))

        self.classifier = nn.Sequential(
            # nn.Dropout(0.5),

            nn.Linear(40*64,256),
            nn.ReLU(),
            # nn.Dropout(0.5),

            nn.Linear(256,128),
            nn.ReLU(),

            nn.Linear(128,7))

    def forward(self,x):
        x=self.features(x)
        x=x.view(-1,40*64)
        x=self.classifier(x)

        return x

#1D - size 2560(0.25초)
class OneD_CNN_third(nn.Module):
    def __init__(self):
        super(One_CNN_third,self).__init__()
        self.features = nn.Sequential(
            #size 2560->640
            nn.Conv2d(1,16,(4,1),stride=(2,1),padding=(1,0), bias=False),
            nn.ReLU(),
            nn.MaxPool2d(1,2),

            #size 640 ->160
            nn.Conv2d(16, 32, (4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            nn.ReLU(),
            nn.MaxPool2d(1, 2),

            #size 160 -> 40
            nn.Conv2d(32, 32,(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            nn.ReLU(),
            nn.MaxPool2d(1, 2))

        self.classifier = nn.Sequential(
            # nn.Dropout(0.5),

            nn.Linear(40*32,256),
            nn.ReLU(),
            # nn.Dropout(0.5),

            nn.Linear(256,128),
            nn.ReLU(),

            nn.Linear(128,7))

    def forward(self,x):
        x=self.features(x)
        x=x.view(-1,40*32)
        x=self.classifier(x)

        return x

# class Latent_CNN(nn.Module):
#     def __init__(self):
#         super(Latent_CNN, self).__init__()
#         self.features = nn.Sequential(
#
#             ##모델 구조 확인
# # cnn = OneD_CNN_first().to(device)
# # summary(cnn, input_size=(1,10240,1))
#
#
# '## CNN train 및 성능 테스트 ----------------------------------------------------------------------------------------------'
def train(train_loader,model,learning_rate,epochs):
    loss_=[]
    n=len(train_loader)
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
        if epoch % 10 == 0:
            print('[%d] loss: %.3f' % (epoch + 1, running_loss / len(train_loader)))

    # plt.plot(loss_)
    # plt.title('Training loss')
    # plt.xlabel('epoch')
    # plt.show()

# train~eval까지 한번에
def train_eval(train_loader, test_loader, model, learning_rate, epochs):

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

    return confusion,precision_ma, recall_ma, f1_ma

def train_eval_auc(train_loader, test_loader, model, learning_rate, epochs):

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


    auc = roc_auc_score(Y, Pred_Y, multi_class='ovr')

    precision_ma = round(precision_ma, 2)
    recall_ma = round(recall_ma, 2)
    f1_ma = round(f1_ma, 2)
    auc = round(auc, 2)

    print('accuracy:%.2f, precision:%.2f, recall:%.2f, f1_score:%.2f, auc:%.2f' % (accuracy, precision_ma, recall_ma, f1_ma,auc))

    return confusion,precision_ma, recall_ma, f1_ma

#train 후 cnn 모델 save
def train_save(train_loader, test_loader, model, learning_rate, epochs):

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
        if epoch % 10 == 0:
            print('[%d] loss: %.3f' % (epoch + 1, running_loss / len(train_loader)))

    # plt.plot(loss_)
    # plt.title('Training loss')
    # plt.xlabel('epoch')
    # plt.show()

    torch.save(cnn.state_dict(),'C:/Users/com/Desktop/pytorch/model/save/cnn/cnn_{}.pth'.format(epoch))

' 안쓰는 것 --------------------------------------------------------------------------------------------------------------'

def evaluate(model, test_loader):
    # accuracy = 0
    # total = 0
    # Y = []
    # Pred_Y = []
    #
    # with torch.no_grad():
    #     model.eval()
    #     for data in test_loader:
    #         x, y = data[0].to(device), data[1].to(device)
    #         Y.append(y)
    #         outputs = model(x)
    #         pred_y = outputs.max(1, keepdim=True)[1]  # torch.max() -> 최대값과 최대값의 위치반환
    #         Pred_Y.append(pred_y)
    #         total += y.size(0)  # 각 배치마다 크기-> 개수 누족(총 개수)
    #         accuracy += (pred_y == y).sum().item()
    #
    # print('acc:%.2f%%' % (100 * accuracy / total))
    accuracy = 0
    total = 0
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
            total += y.size(0)  # 각 배치마다 크기-> 개수 누족(총 개수)
            for i in range(len(y)):
                accuracy += (pred_y[i] == y[i]).sum().item()
            # accuracy += (pred_y == y).sum().item()

    print('acc:%.2f%%' % (100 * accuracy / total))

    return Y, Pred_Y

def eval(model,test_loader):
    y_test, pred = evaluate(model, test_loader)

    for i in range(len(y_test)):
        y_test[i] = y_test[i].detach().cpu().numpy().reshape(-1)

    for i in range(len(pred)):
        pred[i] = pred[i].detach().cpu().numpy().reshape(-1)

    pred = np.concatenate(pred)
    y_test = np.concatenate(y_test)
    confusion = confusion_matrix(y_test, pred)
    accuracy = accuracy_score(y_test, pred)

    precision_ma = precision_score(y_test, pred, average='macro')
    recall_ma = recall_score(y_test, pred, average='macro')
    f1_ma = f1_score(y_test, pred, average='macro')
    print('accuracy:%.2f, precision:%.2f, recall:%.2f, f1_score:%.2f' % (accuracy, precision_ma, recall_ma, f1_ma))

    # eveluate ---------------------------------------------------------------------------------------------------------

def eval_try(model, test_loader):
    Y = []
    Pred_Y = []

    with torch.no_grad():
        cnn.eval()
        for data in test_loader:
            x, y = data[0].to(device), data[1].to(device)
            Y.append(y)
            outputs = cnn(x)
            pred_y = outputs.max(1, keepdim=True)[1]  # torch.max() -> 최대값과 최대값의 위치반환
            Pred_Y.append(pred_y)

    for i in range(len(Y)):
        Y[i] = Y[i].detach().cpu().numpy().reshape(-1)

    for i in range(len(Pred_Y)):
        Pred_Y[i] = Pred_Y[i].detach().cpu().numpy().reshape(-1)

    pred = np.concatenate(Pred_Y)
    Y = np.concatenate(Y)
    confusion = confusion_matrix(Y, Pred_Y)
    accuracy = accuracy_score(Y, Pred_Y)

    precision_ma = precision_score(Y, Pred_Y, average='macro')
    recall_ma = recall_score(Y, Pred_Y, average='macro')
    f1_ma = f1_score(Y, Pred_Y, average='macro')
    print('accuracy:%.2f, precision:%.2f, recall:%.2f, f1_score:%.2f' % (accuracy, precision_ma, recall_ma, f1_ma))

    # eveluate ---------------------------------------------------------------------------------------------------------


def get_clf_eval(y_test, pred):
    for i in range(len(y_test)):
        y_test[i] = y_test[i].detach().cpu().numpy()

    for i in range(len(pred)):
        pred[i] = pred[i].detach().cpu().numpy()

    pred = np.array(pred).reshape(-1, 1)
    y_test = np.array(y_test).reshape(-1, 1)

    confusion = confusion_matrix(y_test, pred)
    accuracy = accuracy_score(y_test, pred)
    precision = precision_score(y_test, pred,average='macro')
    recall = recall_score(y_test, pred,average='macro')
    f1 = f1_score(y_test, pred,average='macro')
    print('accuracy:%.2f, precision:%.2f, recall:%.2f, f1:%.2f'%(accuracy, precision, recall, f1))
    return confusion

#1D
def One_get_clf_eval(y_test, pred):
    for i in range(len(y_test)):
        y_test[i] = y_test[i].detach().cpu().numpy().reshape(-1)

    for i in range(len(pred)):
        pred[i] = pred[i].detach().cpu().numpy().reshape(-1)

    pred = np.concatenate(pred)
    y_test = np.concatenate(y_test)
    confusion = confusion_matrix(y_test, pred)
    accuracy = accuracy_score(y_test, pred)

    precision_ma = precision_score(y_test, pred, average='macro')
    recall_ma = recall_score(y_test, pred, average='macro')
    f1_ma = f1_score(y_test, pred, average='macro')
    print('accuracy:%.2f, precision:%.2f, recall:%.2f, f1_score:%.2f' % (accuracy, precision_ma, recall_ma, f1_ma))

    # precision_w = precision_score(y_test, pred, average='weighted')
    # recall_w = recall_score(y_test, pred, average='weighted')
    # f1_w = f1_score(y_test, pred, average='weighted')
    # print('accuracy:%.2f, precision_w:%.2f, recall_w:%.2f, f1_w:%.2f' % (accuracy, precision_w, recall_w, f1_w))

    return confusion



# macro - 클래스 별 샘플 수 고려 x
# weighted - 클래스 별 샘플 수 고려 o -> 불균형 데이터에 적절

# for i in range(len(y)):
#     y[i] = y[i].detach().cpu().numpy().reshape(-1)
#
# for i in range(len(pred_y)):
#     pred_y[i] = pred_y[i].detach().cpu().numpy().reshape(-1)
#
# pred_y = np.concatenate(pred_y)
# y = np.concatenate(y)



