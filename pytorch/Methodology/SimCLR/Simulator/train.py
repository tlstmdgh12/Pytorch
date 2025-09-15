import Methodology.SimCLR.Simulator.utils as util
import Methodology.SimCLR.Simulator.models as model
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

"""
SimCLR 및 classifier train 관련
"""


class Custom_data(Dataset):
    def __init__(self,aug_1,aug_2):
        self.x_len = aug_1.shape[0]

        self.aug_1 = aug_1.reshape(-1,1,10240,1)
        self.aug_1 = torch.FloatTensor(self.aug_1)         # FloatTensor = 32비트의 부동 소수점 꼴의 텐서 자료형

        self.aug_2 = aug_2.reshape(-1,1,10240,1)
        self.aug_2 = torch.FloatTensor(self.aug_2)

    def __getitem__(self, index):
        x_ =  [self.aug_1[index], self.aug_2[index]]
        return x_

    def __len__(self):
        return self.x_len

#Cls = Classifier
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


def SimCLR_train(query, key, model_, device, simclr_batchsize, simclr_lr, simclr_ep, temperature,
                 model_path, model_name):

    trainset = Custom_data(query, key)
    trainloader = DataLoader(trainset, batch_size=simclr_batchsize, shuffle=True)

    optimizer = optim.Adam(model_.parameters(), lr=simclr_lr, weight_decay=0.0001)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50, eta_min=0)

    for epoch in range(simclr_ep):
        train_start_time = time.time()

        model_.train()
        total_loss = 0

        for data in trainloader:
            aug_1 = data[0]
            aug_2 = data[1]

            aug_1, aug_2 = aug_1.to(device), aug_2.to(device)
            z_1, z_2 = model_(aug_1), model_(aug_2)

            # [2*batch_size, z_dimension]
            z = torch.cat([z_1, z_2], dim=0)
            # z = F.normalize(z, dim=1)

            # similarity_matrix_size = [2*batch_size,2*batch_size]
            similarity_matrix = torch.matmul(z, z.T)

            labels = torch.cat([torch.arange(z_1.size(0)) for i in range(2)], dim=0)
            labels = (labels.unsqueeze(0) == labels.unsqueeze(1)).float()
            labels = labels.to(device)

            # torch.eye(n,) = 대각은 1, 다른 곳은 0으로 채워진 n*n크기 텐서 생성
            # bool을 활용하여 True, False로 반환
            mask = torch.eye(labels.shape[0], dtype=torch.bool).to(device)

            #
            labels = labels[~mask].view(labels.shape[0], -1)
            similarity_matrix = similarity_matrix[~mask].view(similarity_matrix.shape[0], -1)

            positives = similarity_matrix[labels.bool()].view(labels.shape[0], -1)
            negatives = similarity_matrix[~labels.bool()].view(similarity_matrix.shape[0], -1)

            logits = torch.cat([positives, negatives], dim=1)
            labels = torch.zeros(logits.shape[0], dtype=torch.long).to(device)

            logits = logits / temperature

            cross_entropy_loss = nn.CrossEntropyLoss()  # CrossEntropyLoss = softmax + cross-entropy
            loss = cross_entropy_loss(logits, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * z_1.size(0)

        scheduler.step()  # scheduler는 epoch마다 step!

        total_loss /= len(trainloader)

        print(f'SimCLR Epoch : {epoch + 1}  Loss : {total_loss:.3f}')

        train_end_time = time.time() - train_start_time

    torch.save(model_.state_dict(), os.path.join(model_path, model_name))

def Pre_recall_f1(train_loader, test_loader, cls_model, device, learning_rate, epochs):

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


# if __name__ =='__main__':
#
#     data_path = 'D:\\Data\\signal_data\\array\\normalization\\10240'
#     device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
#     batch = 32
#     temperature = 0.5
#
#     Tr_x,Tr_y,Te_x,Te_y = util.Data_sampling(7,data_path,100,50,50)
#     aug_1, aug_2 = util.Augmentation(Tr_x[0], Tr_x[1], Tr_x[2],std_ratio=0.3)
#
#     trainset = util.Custom_data(aug_1, aug_2)
#     trainloader = DataLoader(trainset, batch_size=batch, shuffle=True)
#
#     Enc = model.Encoder().to(device)
#
#     '# train'
#     def SimCLR_train(model_, simclr_lr, simclr_ep, trainloader, temperature, batch_size, model_path, model_name):
#         optimizer = optim.Adam(model_.parameters(), lr=simclr_lr, weight_decay=0.0001)
#         scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50, eta_min=0)
#
#         for epoch in range(simclr_ep):
#             train_start_time = time.time()
#
#             model_.train()
#             total_loss = 0
#
#             for data in trainloader:
#                 aug_1 = data[0]
#                 aug_2 = data[1]
#
#                 aug_1, aug_2 = aug_1.to(device), aug_2.to(device)
#                 z_1, z_2 = model_(aug_1), model_(aug_2)
#
#                 # [2*batch_size, z_dimension]
#                 z = torch.cat([z_1, z_2], dim=0)
#
#                 # sim_matrix = similiar_matrix / sim_matrix_size = [2*batch_size,2*batch_size]
#                 sim_matrix = torch.exp(torch.mm(z, z.t().contiguous()/ temperature))
#
#                 # mask = (대각 값만 0).bool() -> 대각만 False
#                 mask = (torch.ones_like(sim_matrix) - torch.eye(2 * batch_size, device=sim_matrix.device)).bool()
#
#                 # [2*batch_size, 2*batch_size-1] -> 전체 데이터에서 자신과의 내적 계산은 필요없기 때문에 자신과의 계산값은 제외 = neg_sim에 해당
#                 neg_sim = sim_matrix.masked_select(mask).view(2 * batch_size, -1)
#
#                 # 일반적인 텐서의 행렬 곱셈(내적)이 아니라 element-wise 곱셈 활용 -> 두 행렬의 크기가 같을 때 동일한 위치의 원소끼리 곱
#                 # out_1 * out_2 -> 같은 데이터로부터 augmentation 된 것끼리만 연산 함 -> pos_sim 계산에 해당
#                 # sum(out_1 * out_2, dim=-1) -> 같은 행끼리 더함(dimension 요소들의 합)
#                 # pos_sim size = [batch_size,]
#                 pos_sim = torch.exp(torch.sum(z_1 * z_2, dim=-1) / temperature)
#
#                 # [(i,j) , (j,i)]에 대해서 각각 연산 값을 구함 / pos_sim_size [2*batch_size,]
#                 pos_sim = torch.cat([pos_sim, pos_sim], dim=0)
#
#                 # compute loss
#                 loss = (- torch.log(pos_sim / neg_sim.sum(dim=-1))).mean()
#
#                 optimizer.zero_grad()
#                 loss.backward()
#                 optimizer.step()
#
#                 total_loss += loss.item() * batch
#
#             scheduler.step()  # scheduler는 epoch마다 step!
#
#             total_loss /= len(trainloader)
#
#             print(f'SimCLR Epoch : {epoch+1}  Loss : {total_loss:.3f}')
#
#             train_end_time = time.time() - train_start_time
#
#         torch.save(model_.state_dict(), os.path.join(model_path, model_name))
