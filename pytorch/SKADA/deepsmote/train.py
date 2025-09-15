import collections
import torch
import torch.nn as nn
import copy
from torch.utils.data import TensorDataset
import numpy as np
import torch.optim as optim
from torch.utils.data import Dataset,DataLoader
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix,f1_score,roc_auc_score

import time
import os

class Custom_data(Dataset):
    def __init__(self,x_data, y_data):
        self.x_data = x_data.reshape(-1,1,897,1)
        self.x_data = torch.FloatTensor(self.x_data)    # FloatTensor = 32비트의 부동 소수점 꼴의 텐서 자료형
        self.y_data = torch.LongTensor(y_data)          # LongTensor = 64비트의 부호 있는 정수 꼴의 텐서 자료형
        self.len = self.y_data.shape[0]

    def __getitem__(self, index):                       # __getitem__ : 인스턴스 인덱스 접근 method
        return self.x_data[index],self.y_data[index]

    def __len__(self):                                  # __len__(self) : 인스턴스의 리스트 길이를 반환하는 함수
        return self.len

class Test_Custom_data(Dataset):
    def __init__(self,x_data, y_data):
        self.x_data = x_data.reshape(-1,1,897,1)
        self.x_data = torch.FloatTensor(self.x_data)    # FloatTensor = 32비트의 부동 소수점 꼴의 텐서 자료형
        self.len = self.x_data.shape[0]

    def __getitem__(self, index):                       # __getitem__ : 인스턴스 인덱스 접근 method
        return self.x_data[index]

    def __len__(self):                                  # __len__(self) : 인스턴스의 리스트 길이를 반환하는 함수
        return self.len

def DeepSMOTE_train(Tr_x,Tr_y,batch_size_,device,lr_,Enc,Dec,epochs):
    trainset = Custom_data(Tr_x, Tr_y)

    # trainset = Custom_data(X_train, y_train)
    trainloader = DataLoader(trainset, batch_size=batch_size_, shuffle=True)

    criterion = nn.MSELoss()
    criterion = criterion.to(device)

    enc_optim = torch.optim.Adam(Enc.parameters(), lr=lr_)
    dec_optim = torch.optim.Adam(Dec.parameters(), lr=lr_)

    for epoch in range(epochs):
        sum_loss = 0.0
        mse_loss = 0.0
        mse2_loss = 0.0

        Enc.train()
        Dec.train()

        for x, y in trainloader:
            Enc.zero_grad()  # zero_grad() : backpro 하기전에 gradients를 다시 zero로 setting
            Dec.zero_grad()
            x, y = x.to(device), y.to(device)  # x_shape = (batch,1,signal_len,1)
            y_numpy = y.detach().cpu().numpy()

            '#1 Recon.Loss ---------------------------------------------------------------------------------------------'

            z = Enc(x)
            x_hat = Dec(z)

            mse = criterion(x_hat, x)


            '#2 Shuffle Recon.Loss -------------------------------------------------------------------------------------'

            # 2-1  : 0~6(정상과 이상 모두 포함)까지의 label 중 한개 랜덤 선택
            random_label = np.random.choice(2, 1)
            x_choice = Tr_x[Tr_y == random_label]
            y_choice = Tr_y[Tr_y == random_label]

            # 2-2
            x_chocie_len = len(x_choice)
            sample_size = min(x_chocie_len, batch_size_)
            shuffle = np.random.choice(list(range(len(x_choice))), sample_size, replace=False).astype(
                int)  # replace=False -> 비복원추출

            x_sample = x_choice[shuffle]  # x_chocie 최대 batch_size까지만 순서 섞어서 추출
            y_sample = y_choice[shuffle]  # y_chocie 최대 batch_size까지만 순서 섞어서 추출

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
            x_sample = x_sample.reshape(x_sample.shape[0], 1, x_sample.shape[1], 1)
            x_sample = Enc(x_sample)
            # print('xclass ',xclass.shape)

            x_sample = x_sample.detach().cpu().numpy()  # detach = torch에서는 tensor 연산을 모두 기록하고 하는데 연산 기록으로부터 분리한 tensor을 반환하는 method

            z_sample_new = (x_sample[[change_order], :])  # x_sample을 encoder 후 z를 순서 바꿈
            z_sample_new = np.squeeze(z_sample_new)

            z_sample_new = torch.Tensor(z_sample_new)
            z_sample_new = z_sample_new.to(device)

            x_sample_hat = Dec(z_sample_new)

            mse2 = criterion(x_sample_hat, x_sample_new)  # 순서

            comb_loss = mse2 + mse
            comb_loss.backward()

            enc_optim.step()
            dec_optim.step()

            sum_loss += comb_loss.item() * x.size(0)
            mse_loss += mse.item() * x.size(0)
            mse2_loss += mse2.item() * x.size(0)

        sum_loss = sum_loss / len(trainloader)
        mse_loss = mse_loss / len(trainloader)
        mse2_loss = mse2_loss / len(trainloader)

        if epoch % 5 == 0:
            print(
                'Epoch: {} \tSum Loss: {:.3f} \tmse loss: {:.3f} \tmse2 loss: {:.3f}'.format(epoch, sum_loss, mse_loss,
                                                                                             mse2_loss))
   # model 저장
   #  torch.save(Enc.state_dict(), os.path.join(enc_dir, model))
   #  torch.save(Dec.state_dict(), os.path.join(dec_dir, model))

    trained_enc = copy.deepcopy(Enc.state_dict())
    trained_dec = copy.deepcopy(Dec.state_dict())

    return trained_enc,trained_dec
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



