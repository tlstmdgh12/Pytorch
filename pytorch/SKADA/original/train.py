import collections
import torch
import torch.nn as nn
import copy
from torch.utils.data import TensorDataset
import numpy as np
import torch.optim as optim
from torch.utils.data import Dataset,DataLoader
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix,f1_score,roc_auc_score
from scipy.signal import savgol_filter
import time
import os

class Custom_data(Dataset):
    def __init__(self,x_data, y_data):
        self.x_data = x_data.reshape(-1,1,1020,1)
        self.x_data = torch.FloatTensor(self.x_data)    # FloatTensor = 32비트의 부동 소수점 꼴의 텐서 자료형
        self.y_data = torch.LongTensor(y_data)          # LongTensor = 64비트의 부호 있는 정수 꼴의 텐서 자료형
        self.len = self.y_data.shape[0]

    def __getitem__(self, index):                       # __getitem__ : 인스턴스 인덱스 접근 method
        return self.x_data[index],self.y_data[index]

    def __len__(self):                                  # __len__(self) : 인스턴스의 리스트 길이를 반환하는 함수
        return self.len



class Test_Custom_data(Dataset):
    def __init__(self,x_data):
        self.x_data = x_data.reshape(-1,1,1020,1)
        self.len = self.x_data.shape[0]
        self.x_data = torch.FloatTensor(self.x_data)    # FloatTensor = 32비트의 부동 소수점 꼴의 텐서 자료형

    def __getitem__(self, index):                       # __getitem__ : 인스턴스 인덱스 접근 method
        return self.x_data[index]

    def __len__(self):                                  # __len__(self) : 인스턴스의 리스트 길이를 반환하는 함수
        return self.len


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
