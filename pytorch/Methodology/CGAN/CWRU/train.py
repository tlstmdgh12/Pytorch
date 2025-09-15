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
from torchvision.utils import make_grid
from matplotlib import pyplot as plt
from sklearn.preprocessing import MaxAbsScaler
from sklearn.preprocessing import MinMaxScaler
from torchsummary import summary
from torch.utils.data import Dataset,DataLoader
from sklearn.naive_bayes import GaussianNB
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix,f1_score,roc_auc_score

# scaler = MinMaxScaler() # 0~1 정규화

# G = Generator2().to(device)
# D = Discriminator2().to(device)

# summary(G, input_size=(100,1),(7))
# summary(D, input_size=(1,10240),(7,10240))

'## data loader---------------------------------------------------------------------------------------------------------'


# class Custom_data(Dataset):
#     def __init__(self, x_data, y_data):
#         self.x_data = x_data.reshape(-1,1,1024,1)
#         self.x_data = torch.FloatTensor(self.x_data)    # FloatTensor = 32비트의 부동 소수점 꼴의 텐서 자료형
#         self.y_data = torch.LongTensor(y_data)                          # LongTensor = 64비트의 부호 있는 정수 꼴의 텐서 자료형
#         self.len = self.y_data.shape[0]
#
#     def __getitem__(self, index):                                       # __getitem__ : 인스턴스 인덱스 접근 method
#         return self.x_data[index], self.y_data[index]
#
#     def __len__(self):                                                  # __len__(self) : 인스턴스의 리스트 길이를 반환하는 함수
#         return self.len
# def weights_init(m):
#     classname = m.__class__.__name__
#     if classname.find('Conv') != -1:
#         nn.init.normal_(m.weight.data, 0.0, 0.02)
#     elif classname.find('BatchNorm') != -1:
#         nn.init.normal_(m.weight.data, 1.0, 0.02)
#         nn.init.constant_(m.bias.data, 0)
#
# def CGAN_train(Tr_x, Tr_y, Tr_batch_size, netG, netD, epochs, device, cgan_dir, model_name):
#     '#1 Setting---------------------------------------------------------------------------------------------------------'
#     Tr_x = Tr_x.reshape(-1, 1, 1024, 1)  # (batch_size,channel,h,w)
#
#     trainset = Custom_data(Tr_x, Tr_y)
#     train_loader = DataLoader(trainset, batch_size=Tr_batch_size, shuffle=True)
#
#     netD.apply(weights_init)
#     netG.apply(weights_init)
#
#     criterion = nn.BCELoss()
#
#     optimizerD = optim.Adam(netD.parameters(), lr=1e-4, betas=(0.5, 0.999))
#     optimizerG = optim.Adam(netG.parameters(), lr=1e-4, betas=(0.5, 0.999))
#     # optimizerD = optim.Adam(netD.parameters(), lr=1e-4)
#     # optimizerG = optim.Adam(netG.parameters(), lr=1e-4)
#
#     # G의 input이 될 condition variable(labels) 생성기 - size(7,7)
#     onehot = torch.zeros(7, 7).scatter_(1, torch.tensor([0, 1, 2, 3, 4, 5, 6]).view(7, 1), 1)  # scatter_()
#
#     # D의 input이 될 condition variable(labels) 생성기 - size(6,6,10240)
#     fill = torch.zeros([7, 7, 1024])
#     for i in range(7):
#         fill[i, i, :] = 1
#
#     '#2 Train GAN ------------------------------------------------------------------------------------------------------'
#     loss_D = []
#     loss_G = []
#     D_X = []
#     D_G_Z = []
#
#     for epoch in range(epochs):
#         for x, y_labels in train_loader:
#             '##2-1 real_signal과 그와 대응되는 condition(y) 생성 -----------------------------------------------------------'
#             real_signal = x.to(device)
#             real_signal = real_signal.view(-1, 1, 1024)  # real_signal=(batch_size, 1, sample_len)
#
#             real_signal_condition = fill[y_labels].to(device)  # real_signal_condition = (batch_size, 클래스 갯수, sample_len)
#
#             batch_size = real_signal.size(0)
#
#             real_label = torch.full((batch_size,), 1., dtype=torch.float, device=device)
#             fake_label = torch.full((batch_size,), 0., dtype=torch.float, device=device)
#
#             '##2-2 fake에 해당되는 latent variable과 그와 대응되는 condition(y) 생성------------------------------------------'
#
#             ### latent variable(z), ramdom condition(y)
#             z = torch.randn(batch_size, 100, 1, device=device)
#             condition_gen = (torch.rand(batch_size, 1) * 7).type(
#                 torch.LongTensor).squeeze()  # 배치 사이즈만큼 condition(label) 랜덤으로 생성
#
#             ### condition_gen(ramdom condition(y))을 G에 들어갈 수 있는 shape으로 변형 -> shape(batch_size,클래스 갯수,1)
#             G_condition = onehot[condition_gen].to(device)
#             G_condition = G_condition.view(-1, 7, 1)
#
#             ### condition_gen(ramdom condition(y))을 D에 들어갈 수 있는 shape으로 변형-> shape(batch_size,클래스 갯수,10240)
#             D_condition = fill[condition_gen].to(device)
#
#             '##2-3 train netD -------------------------------------------------------------------------------------------'
#             netD.zero_grad()
#
#             output = netD(real_signal, real_signal_condition).view(-1)
#             errD_real = criterion(output, real_label)
#             D_x = output.mean().item()  # D_x -> D(x)
#
#             fake_signal = netG(z, G_condition)
#             output = netD(fake_signal.detach(), D_condition).view(-1)
#             errD_fake = criterion(output, fake_label)
#             D_G_z = output.mean().item()  # D_G_z1 = D(G(Z))의 output
#
#             errD = (errD_real + errD_fake) / 2  # 일반 dcgan
#             errD.backward()
#
#             optimizerD.step()
#
#             '##2-4 train netG -------------------------------------------------------------------------------------------'
#             netG.zero_grad()
#
#             output = netD(fake_signal, D_condition).view(-1)
#             # loss log(D(G(z)))
#             errG = criterion(output, real_label)
#             # save values for plots
#             errG.backward()
#             optimizerG.step()
#
#         loss_D.append(round(errD.item(), 2))
#         loss_G.append(round(errG.item(), 2))
#         D_X.append(round(D_x, 2))
#         D_G_Z.append(round(D_G_z, 2))
#
#         print('[%d/%d]\tLoss_D: %.3f\tLoss_G: %.3f\tD(x): %.3f\tD(G(z)): %.3f'
#               % (epoch + 1, epochs, errD.item(), errG.item(), D_x, D_G_z))
#
#         '#3 Save generator model---------------------------------------------------------------------------------------'
#
#         # torch.save(netG.state_dict(), 'C:/Users/com/Desktop/pytorch/GAN/models/ONEGAN/10240/WOD/dcgan_netG_{}.pth'.format(epoch))
#         # os.chdir('C:/Users/com/Desktop/pytorch/model/save/CGAN')
#         # PATH = os.getcwd()
#         # model_name = 'cGAN_netG_{}.pth'.format(epoch)
#         save_model_path = os.path.join(cgan_dir, model_name)
#
#     torch.save(netG.state_dict(), save_model_path)\

class Custom_data(Dataset):
    def __init__(self, x_data, y_data):
        self.x_data = x_data.reshape(-1, 1, 1024, 1)
        self.x_data = torch.FloatTensor(self.x_data)  # FloatTensor = 32비트의 부동 소수점 꼴의 텐서 자료형
        self.y_data = torch.LongTensor(y_data)  # LongTensor = 64비트의 부호 있는 정수 꼴의 텐서 자료형
        self.len = self.y_data.shape[0]

    def __getitem__(self, index):  # __getitem__ : 인스턴스 인덱스 접근 method
        return self.x_data[index], self.y_data[index]

    def __len__(self):  # __len__(self) : 인스턴스의 리스트 길이를 반환하는 함수
        return self.len
def weights_init(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find('BatchNorm') != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)

def CGAN_train(Tr_x, Tr_y, Tr_batch_size, netG, netD, epochs, device, cgan_dir, model_name):
    '#1 Setting---------------------------------------------------------------------------------------------------------'
    Tr_x = Tr_x.reshape(-1, 1, 1024, 1)  # (batch_size,channel,h,w)

    trainset = Custom_data(Tr_x, Tr_y)
    train_loader = DataLoader(trainset, batch_size=Tr_batch_size, shuffle=True)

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
    fill = torch.zeros([7, 7, 1024])
    for i in range(7):
        fill[i, i, :] = 1

    '#2 Train GAN ------------------------------------------------------------------------------------------------------'
    loss_D = []
    loss_G = []
    D_X = []
    D_G_Z = []

    for epoch in range(epochs):
        for x, y_labels in train_loader:
            '##2-1 real_signal과 그와 대응되는 condition(y) 생성 -----------------------------------------------------------'
            real_signal = x.to(device)
            real_signal = real_signal.view(-1, 1, 1024)  # real_signal=(batch_size, 1, sample_len)

            real_signal_condition = fill[y_labels].to(device)  # real_signal_condition = (batch_size, 클래스 갯수, sample_len)

            batch_size = real_signal.size(0)

            real_label = torch.full((batch_size,), 1., dtype=torch.float, device=device)
            fake_label = torch.full((batch_size,), 0., dtype=torch.float, device=device)

            '##2-2 fake에 해당되는 latent variable과 그와 대응되는 condition(y) 생성------------------------------------------'

            ### latent variable(z), ramdom condition(y)
            z = torch.randn(batch_size, 100, 1, device=device)
            condition_gen = (torch.rand(batch_size, 1) * 7).type(
                torch.LongTensor).squeeze()  # 배치 사이즈만큼 condition(label) 랜덤으로 생성

            ### condition_gen(ramdom condition(y))을 G에 들어갈 수 있는 shape으로 변형 -> shape(batch_size,클래스 갯수,1)
            G_condition = onehot[condition_gen].to(device)
            G_condition = G_condition.view(-1, 7, 1)

            ### condition_gen(ramdom condition(y))을 D에 들어갈 수 있는 shape으로 변형-> shape(batch_size,클래스 갯수,10240)
            D_condition = fill[condition_gen].to(device)

            '##2-3 train netD -------------------------------------------------------------------------------------------'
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

            '##2-4 train netG -------------------------------------------------------------------------------------------'
            netG.zero_grad()

            output = netD(fake_signal, D_condition).view(-1)
            # loss log(D(G(z)))
            errG = criterion(output, real_label)
            # save values for plots
            errG.backward()
            optimizerG.step()

        loss_D.append(round(errD.item(), 2))
        loss_G.append(round(errG.item(), 2))
        D_X.append(round(D_x, 2))
        D_G_Z.append(round(D_G_z, 2))

        print('[%d/%d]\tLoss_D: %.3f\tLoss_G: %.3f\tD(x): %.3f\tD(G(z)): %.3f'
              % (epoch + 1, epochs, errD.item(), errG.item(), D_x, D_G_z))

        '#3 Save generator model---------------------------------------------------------------------------------------'

        # torch.save(netG.state_dict(), 'C:/Users/com/Desktop/pytorch/GAN/models/ONEGAN/10240/WOD/dcgan_netG_{}.pth'.format(epoch))
        # os.chdir('C:/Users/com/Desktop/pytorch/model/save/CGAN')
        # PATH = os.getcwd()
        # model_name = 'cGAN_netG_{}.pth'.format(epoch)
    if not os.path.exists(cgan_dir):
        os.makedirs(cgan_dir)

    torch.save(netG.state_dict(), os.path.join(cgan_dir, model_name))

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

    auroc = roc_auc_score(y_test_onehotvector, y_score, multi_class='ovr', average='macro')
    auroc = round(auroc, 2)

    print("AUROC_score: ", auroc)

    return auroc































