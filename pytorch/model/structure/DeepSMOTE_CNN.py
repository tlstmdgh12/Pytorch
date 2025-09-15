import model.structure.CNN as Cnn
import load.Data_load as load
import collections
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset
import numpy as np
from sklearn.neighbors import NearestNeighbors
from matplotlib import pyplot as plt
from torchsummary import summary
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix,f1_score
from collections import Counter
import time
import os
torch.cuda.empty_cache() #gpu 캐시 데이터 삭제 - gpu out-of-memory 해결
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

#cnn으로 학습
class CNN(nn.Module):
    def __init__(self):
        super(CNN,self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=64, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            nn.ReLU(),
            nn.MaxPool2d(1, 2),

            nn.Conv2d(64,128,(4,1),stride=(2,1),padding=(1,0), bias=False),
            nn.ReLU(),
            nn.MaxPool2d(1,2),

            nn.Conv2d(128, 256, (4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            nn.ReLU(),
            nn.MaxPool2d(1, 2),

            nn.Conv2d(256, 512,(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            nn.ReLU(),
            nn.MaxPool2d(1, 2))

        self.latent = nn.Sequential(
            # nn.Dropout(0.5),

            nn.Linear(40*512,100))
            # nn.ReLU(),
            # nn.Dropout(0.5),

            # nn.Linear(512,128))

        self.classifier = nn.Sequential(
            nn.ReLU(),
            nn.Linear(100,7))

    def forward(self,x):
        x=self.features(x)
        x=x.view(-1,40*512)

        x=self.latent(x)
        x=self.classifier(x)

        return x

class Encoder(nn.Module):
    def __init__(self):
        super(Encoder, self).__init__()
        # convolutional filters, work excellent with signal data
        self.features = nn.Sequential(

            # size 10240->2560
            nn.Conv2d(in_channels=1, out_channels=64, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            # nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True),
            # nn.Tanh(),
            # nn.ReLU(True),
            # nn.Dropout(0.3),
            nn.MaxPool2d(1, 2),

            #size 2560->640
            nn.Conv2d(64,128,kernel_size=(4,1),stride=(2,1),padding=(1,0), bias=False),
            # nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            # nn.Tanh(),
            # nn.ReLU(True),
            # nn.Dropout(0.3),
            nn.MaxPool2d(1, 2),

            #size 640->160
            nn.Conv2d(128, 256, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            # nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            # nn.Tanh(),
            # nn.ReLU(True),
            # nn.Dropout(0.3),
            nn.MaxPool2d(1, 2),

            # size 160 -> 40
            nn.Conv2d(256, 512, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            # nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            # nn.Tanh(),
            # nn.ReLU(True),
            # nn.Dropout(0.3),
            nn.MaxPool2d(1, 2))

        # final layer is fully connected
        self.latent = nn.Sequential(
            nn.Linear(40 * 512, 100))

    def forward(self, x):
         x = self.features(x)
         x = x.view(-1, 40 * 512)
         x = self.latent(x)

         return x

class Decoder(nn.Module):
    def __init__(self):
        super(Decoder, self).__init__()

        self.fc = nn.Sequential(
            nn.Linear(100, 512 * 40 * 1),
            nn.ReLU())

        # deconvolutional filters, essentially inverse of convolutional filters
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(512, 256, kernel_size=(8, 1), stride=(4, 1), padding=(2, 0), bias=False),
            # nn.BatchNorm2d(128),
            # nn.ReLU(True),
            nn.LeakyReLU(0.2, inplace=True),
            # nn.Dropout(0.3),

            nn.ConvTranspose2d(256, 128, kernel_size=(8, 1), stride=(4, 1), padding=(2, 0), bias=False),
            # nn.BatchNorm2d(64),
            # nn.ReLU(True),
            nn.LeakyReLU(0.2, inplace=True),
            # nn.Dropout(0.3),

            nn.ConvTranspose2d(128, 64, kernel_size=(8, 1), stride=(4, 1), padding=(2, 0), bias=False),
            # nn.BatchNorm2d(32),
            # nn.ReLU(True),
            nn.LeakyReLU(0.2, inplace=True),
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

#CNN train 이후 모델 save
def CNN_Train_save(train_loader,learning_rate, epochs):

    cnn = CNN().to(device)

    # Train -----------------------------------------------------------------------------------------------------------
    loss_ = []
    n = len(train_loader)
    optimizer = torch.optim.Adam(cnn.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(epochs):
        running_loss = 0.0
        for data in train_loader:
            inputs, labels = data[0].to(device), data[1].to(device)
            outputs = cnn(inputs)
            optimizer.zero_grad()
            # loss = criterion(outputs, labels.squeeze(dim=-1)) #squeeze = 차원이 1인건 없앰
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        loss_.append(running_loss / n)
        if epoch % 10 == 0:
            print('[%d] loss: %.3f' % (epoch + 1, running_loss / len(train_loader)))

    plt.plot(loss_)
    plt.title('Training loss')
    plt.xlabel('epoch')
    plt.show()

    torch.save(cnn.state_dict(),'C:/Users/com/Desktop/pytorch/model/save/deepsmote_cnn/cnn_{}.pth'.format(epoch))

    # eval ------------------------------------------------------------------------------------------------------------
    #
    # Y = []
    # Pred_Y = []
    #
    # with torch.no_grad():
    #     cnn.eval()
    #     for data in test_loader:
    #         x, y = data[0].to(device), data[1].to(device)
    #         Y.append(y)
    #         outputs = cnn(x)
    #         pred_y = outputs.max(1, keepdim=True)[1]  # torch.max() -> 최대값과 최대값의 위치반환
    #         Pred_Y.append(pred_y)
    #
    # for i in range(len(Y)):
    #     Y[i] = Y[i].detach().cpu().numpy().reshape(-1)
    #
    # for i in range(len(Pred_Y)):
    #     Pred_Y[i] = Pred_Y[i].detach().cpu().numpy().reshape(-1)
    #
    # Pred_Y = np.concatenate(Pred_Y)
    # Y = np.concatenate(Y)
    # confusion = confusion_matrix(Y, Pred_Y)
    # accuracy = accuracy_score(Y, Pred_Y)
    #
    # precision_ma = precision_score(Y, Pred_Y, average='macro')
    # recall_ma = recall_score(Y, Pred_Y, average='macro')
    # f1_ma = f1_score(Y, Pred_Y, average='macro')
    #
    # precision_ma = round(precision_ma, 2)
    # recall_ma = round(recall_ma, 2)
    # f1_ma = round(f1_ma, 2)
    #
    # print('accuracy:%.2f, precision:%.2f, recall:%.2f, f1_score:%.2f' % (accuracy, precision_ma, recall_ma, f1_ma))

    # return f1_ma

#Cost-sensitive CNN train 이후 모델 save
def Cost_CNN_Train_save(train_loader,learning_rate, epochs):

    cnn = CNN().to(device)
    total_label = []

    for data in train_loader:
        inputs, labels = data[0].to(device), data[1].to(device)

        labels_list = labels.tolist()
        total_label.extend(labels_list) #list extend -> 하나의 리스트에 요소만 계속 추가

    class_weights = compute_class_weight(class_weight="balanced", classes=np.unique(total_label), y=total_label) # (전체 샘플 수 / 각 class의 샘플 수)로 weight 계산 후 정규화하여 사용
    class_weights = torch.FloatTensor(class_weights).to(device)

    # Train -----------------------------------------------------------------------------------------------------------
    loss_ = []
    n = len(train_loader)
    optimizer = torch.optim.Adam(cnn.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss(weight=class_weights,reduction='mean')

    for epoch in range(epochs):
        running_loss = 0.0
        for data in train_loader:
            inputs, labels = data[0].to(device), data[1].to(device)
            optimizer.zero_grad()
            outputs = cnn(inputs)
            # loss = criterion(outputs, labels.squeeze(dim=-1)) #squeeze = 차원이 1인건 없앰
            loss = criterion(outputs, labels)  # CIFAR10용
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        loss_.append(running_loss / n)
        if epoch % 10 == 0:
            print('[%d] loss: %.3f' % (epoch + 1, running_loss / len(train_loader)))

    plt.plot(loss_)
    plt.title('Training loss')
    plt.xlabel('epoch')
    plt.show()

    torch.save(cnn.state_dict(),'C:/Users/com/Desktop/pytorch/model/save/deepsmote_cnn/cnn_{}.pth'.format(epoch))

    # eval ------------------------------------------------------------------------------------------------------------
    #
    # Y = []
    # Pred_Y = []
    #
    # with torch.no_grad():
    #     cnn.eval()
    #     for data in test_loader:
    #         x, y = data[0].to(device), data[1].to(device)
    #         Y.append(y)
    #         outputs = cnn(x)
    #         pred_y = outputs.max(1, keepdim=True)[1]  # torch.max() -> 최대값과 최대값의 위치반환
    #         Pred_Y.append(pred_y)
    #
    # for i in range(len(Y)):
    #     Y[i] = Y[i].detach().cpu().numpy().reshape(-1)
    #
    # for i in range(len(Pred_Y)):
    #     Pred_Y[i] = Pred_Y[i].detach().cpu().numpy().reshape(-1)
    #
    # Pred_Y = np.concatenate(Pred_Y)
    # Y = np.concatenate(Y)
    # confusion = confusion_matrix(Y, Pred_Y)
    # accuracy = accuracy_score(Y, Pred_Y)
    #
    # precision_ma = precision_score(Y, Pred_Y, average='macro')
    # recall_ma = recall_score(Y, Pred_Y, average='macro')
    # f1_ma = f1_score(Y, Pred_Y, average='macro')
    #
    # precision_ma = round(precision_ma, 2)
    # recall_ma = round(recall_ma, 2)
    # f1_ma = round(f1_ma, 2)
    #
    # print('accuracy:%.2f, precision:%.2f, recall:%.2f, f1_score:%.2f' % (accuracy, precision_ma, recall_ma, f1_ma))

    # return f1_ma

#CNN Train 이후 모델 save 안하고 eval만
def CNN_Train_eval(train_loader,test_loader,learning_rate, epochs):

    cnn = CNN().to(device)

    # Train -----------------------------------------------------------------------------------------------------------
    loss_ = []
    n = len(train_loader)
    optimizer = torch.optim.Adam(cnn.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(epochs):
        running_loss = 0.0
        for data in train_loader:
            inputs, labels = data[0].to(device), data[1].to(device)
            optimizer.zero_grad()
            outputs = cnn(inputs)
            # loss = criterion(outputs, labels.squeeze(dim=-1)) #squeeze = 차원이 1인건 없앰
            loss = criterion(outputs, labels)  # CIFAR10용
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        loss_.append(running_loss / n)
        if epoch % 10 == 0:
            print('[%d] loss: %.3f' % (epoch + 1, running_loss / len(train_loader)))

    plt.plot(loss_)
    plt.title('Training loss')
    plt.xlabel('epoch')
    plt.show()

    # torch.save(cnn.state_dict(),'C:/Users/com/Desktop/pytorch/model/save/deepsmote_cnn/cnn_{}.pth'.format(epoch))

    #eval ------------------------------------------------------------------------------------------------------------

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

    return f1_ma

#Cost_sensitive CNN Train 이후 모델 save 안하고 eval만
def Cost_CNN_Train_eval(train_loader,test_loader,learning_rate, epochs):

    cnn = CNN().to(device)
    total_label = []

    for data in train_loader:
        class_x, class_y = data[0].to(device), data[1].to(device)

        # labels_numpy = labels.cpu().numpy()
        labels_list = class_y.tolist()
        total_label.extend(labels_list)

        # label_num = Counter(total_label)

        # print(Counter(total_label))

    class_weights = compute_class_weight(class_weight="balanced", classes=np.unique(total_label), y=total_label)
    # class_weights = torch.tensor(class_weights, dtype=torch.float)
    class_weights = torch.FloatTensor(class_weights).to(device)

    # Train -----------------------------------------------------------------------------------------------------------
    loss_ = []
    n = len(train_loader)
    optimizer = torch.optim.Adam(cnn.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss(weight=class_weights,reduction='mean')

    for epoch in range(epochs):
        running_loss = 0.0
        for data in train_loader:
            inputs, labels = data[0].to(device), data[1].to(device)
            optimizer.zero_grad()
            outputs = cnn(inputs)
            # loss = criterion(outputs, labels.squeeze(dim=-1)) #squeeze = 차원이 1인건 없앰
            loss = criterion(outputs, labels)  # CIFAR10용
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        loss_.append(running_loss / n)
        if epoch % 10 == 0:
            print('[%d] loss: %.3f' % (epoch + 1, running_loss / len(train_loader)))

    plt.plot(loss_)
    plt.title('Training loss')
    plt.xlabel('epoch')
    plt.show()

    # torch.save(cnn.state_dict(),'C:/Users/com/Desktop/pytorch/model/save/deepsmote_cnn/cnn_{}.pth'.format(epoch))

    #eval ------------------------------------------------------------------------------------------------------------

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

    return f1_ma

def DeepSMOTE_train(encoder,decoder,learing_rate,epochs,batch_size,train_x,train_y,train_loader,save_loss):

    '#1 pre-trained 된 CNN 모델 가져오기 ---------------------------------------------------------------------------------'

    #CNN 모델 경로
    os.chdir('C:/Users/com/Desktop/pytorch/model/save/deepsmote_cnn')
    Deep_PATH = os.getcwd()
    deep_path = os.path.join(Deep_PATH, 'cnn_12.pth')

    #모델 가중치 중 필요한 부분만 가져오기
    state_cnn = torch.load(deep_path)

    del state_cnn['classifier.1.weight']
    del state_cnn['classifier.1.bias']

    state_cnn.update({'features.0.weight': encoder.state_dict()['features.0.weight']})
    state_cnn.update({'latent.0.weight': encoder.state_dict()['latent.0.weight']})
    state_cnn.update({'latent.0.bias': encoder.state_dict()['latent.0.bias']})

    #cnn의 가중치를 encoder에 update
    encoder.load_state_dict(state_cnn, strict=False)

    '#2 Deepsmote fine-tunning ------------------------------------------------------------------------------------------'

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

        '# x shape = (batch size,1,signal_len,1)'
        for x, y in train_loader:
            encoder.zero_grad()
            decoder.zero_grad()
            x, y = x.to(device), y.to(device)  # x = (batch,1,signal_len,1)
            y_numpy = y.detach().cpu().numpy()
            # y_numpy = y.detach().numpy() 이걸로 해도 노상관 detach 의미 정확히 알기

            '#1 Recon.Loss -------------------------------------------------------------------------------------------------'

            z = encoder(x)
            x_hat = decoder(z)

            mse = criterion(x_hat, x)

            '#2 Shuffle Recon.Loss -------------------------------------------------------------------------------------------------'

            # 2-1 0~6(정상과 이상 모두 포함)까지의 label 중 한개 랜덤 선택
            random_label = np.random.choice(7, 1)
            x_choice = train_x[train_y == random_label]
            y_choice = train_y[train_y == random_label]

            # 2-2
            x_chocie_len = len(x_choice)
            sample_size = min(x_chocie_len, batch_size)  # Shuflfle recon을 구하기 위한 샘플 사이즈는 최대 batch size만큼만 사용
            shuffle = np.random.choice(list(range(len(x_choice))), sample_size, replace=False).astype( int)  # replace=False -> 비복원추출

            x_sample = x_choice[shuffle]  # x_chocie 최대 batch size만큼만 순서 섞어서 추출
            y_sample = y_choice[shuffle]  # y_chocie 최대 batch size만큼만 순서 섞어서 추출

            x_sample_len = len(x_sample)

            x_sample_minus = np.arange(1, x_sample_len)  # x_sample_minus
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
            x_sample = encoder(x_sample)
            # print('xclass ',xclass.shape)

            x_sample = x_sample.detach().cpu().numpy()

            z_sample_new = (x_sample[[change_order], :])  # x_sample을 encoder 후 z를 순서 바꿈
            z_sample_new = np.squeeze(z_sample_new)
            # print('xc enc ',xc_enc.shape)

            z_sample_new = torch.Tensor(z_sample_new)
            z_sample_new = z_sample_new.to(device)

            x_sample_hat = decoder(z_sample_new)

            mse2 = criterion(x_sample_hat, x_sample_new)  # 순서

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
    torch.save(encoder.state_dict(),'C:/Users/com/Desktop/pytorch/model/save/deepsmote_cnn/enc_{}.pth'.format(epoch))
    torch.save(decoder.state_dict(),'C:/Users/com/Desktop/pytorch/model/save/deepsmote_cnn/dec_{}.pth'.format(epoch))

def Agumentation(encoder,decoder,train_x,train_y,enc_type,dec_type,generated_num,k):
    train_x = train_x.reshape(train_x.shape[0], 1, -1, 1)

    # 모델 경로 설정
    os.chdir('C:/Users/com/Desktop/pytorch/model/save/deepsmote_cnn')
    ENC_PATH = os.getcwd()
    enc_path = os.path.join(ENC_PATH, enc_type)

    os.chdir('C:/Users/com/Desktop/pytorch/model/save/deepsmote_cnn')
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
            label = np.where(train_y == labels[i])
            num = len(label[0])
            label_num.append(num)

        for i in range(1, len(labels)):
            xclass, yclass = Get_minor_class(train_x, train_y, i)
            xclass = torch.Tensor(xclass)
            xclass = xclass.to(device)
            xclass = encoder(xclass)
            xclass = xclass.detach().cpu().numpy()

            # n = (label_num[0] - label_num[i]) # 생성된 샘플 데이터와 원본 데이터를 합산한 데이터의 개수를 원본 major 갯수에 동일하게 하기 위해서
            n = generated_num  # 생성할 데이터 갯수

            xsamp, ysamp = G_SM1(xclass, yclass, k, n, i)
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

    return total_generated_x, total_generated_y

def Get_minor_class(train_x,train_y,c):
    x_class = train_x[train_y == c]  #x_class -> c랑 label이 같은 데이터에서 x 데이터 추출
    y_class = train_y[train_y == c]  #y_class -> c랑 label이 같은 데이터에서 y 데이터 추출

    return x_class, y_class
    # return xclass, yclass

def G_SM1(X, y,k, n_to_sample, cl):
    # fitting the model
    nn = NearestNeighbors(n_neighbors=k, n_jobs=1)
    nn.fit(X)
    dist, ind = nn.kneighbors(X)

    # generating samples
    base_indices = np.random.choice(list(range(len(X))), n_to_sample)
    neighbor_indices = np.random.choice(list(range(1, k)), n_to_sample)

    X_base = X[base_indices]
    X_neighbor = X[ind[base_indices, neighbor_indices]]

    samples = X_base + np.multiply(np.random.rand(n_to_sample, 1), X_neighbor - X_base)

    # use 10 as label because 0 to 9 real classes and 1 fake/smoted = 10
    return samples, [cl] * n_to_sample



#---------------------------------------------------------------------------------------------------------------------
#
# Total_f1 = []
#
# for i in range(20):
#     Major_x,Major_y=load.ONE_sample_Read('D:/Data/signal_data/array/normalization/10240')
#
#     Major_x = Major_x[:4800]
#     Major_y = Major_y[:4800]
#
#     # mj shuffle
#     np.random.shuffle(Major_x)
#
#     # minor 로드 / sample 갯수 10240 - (4850/3000), 5120 - (9700/6000), 2560 -(19400/12000)
#     S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y=load.ONE_mi_sample_Read('D:/Data/signal_data/csv/normalization/10240',1,48,48*2,10240,42) #97,3
#
#
#     Train_x, Train_y, Test_x, Test_y = Cnn.One_all_data_split(Major_x, Major_y, S_Minor_x, S_Minor_y, W_Minor_x, W_Minor_y,7, 7, 1)
#
#     # trainset,testset,train_loader,test_loader = Cnn.OneD_Data_loader(Train_x,Train_y,Test_x,Test_y,16,32,1)
#     train_loader, test_loader = Cnn.OneD_Data_loader(Train_x, Train_y, Test_x, Test_y, 16, 32, 1)
#     #
#     f1 = CNN_Train_eval(train_loader,test_loader,0.0005,12)
#
#     Total_f1.append(f1)
#
#
# average_f1 = round(sum(Total_f1)/20,3)
#

# ex_label = [0] * 100 + [1] * 50 + [2] * 5
# compute_class_weight(class_weight = "balanced" , classes=np.unique(label),  y = label)
#
































