import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset,DataLoader
from torchvision import datasets, transforms
from sklearn.neighbors import NearestNeighbors
import numpy as np
import pandas as pd
import warnings
from sklearn.manifold import TSNE
import tqdm
import matplotlib.pyplot as plt
import MoCo.models as model
import MoCo.main_moco as moco
import copy
import time
import model.structure.DeepSMOTE as Deep
import model.structure.CNN as Cnn

input = torch.randn(10,3,4)
mat2 = torch.randn(10,4,5)

input_1 = torch.randn(10,3,4)
mat2_1 = torch.randn(10,4,5)

res= torch.bmm(input,mat2)
res_1= torch.bmm(input_1,mat2_1)

sum = (res + res_1)/2

ex = res_1 - sum
'==================================================='
classes = [0,1,2,3,4,5,6,7,8,9]

# En = Encoder().to(device)
# summary(En, (1,28,28))
#
# De = Decoder().to(device)
# summary(De, (64,1,128))

'==================================================='

class Deep_Mnist_Custom_Data(Dataset):
    def __init__(self, x_data, y_data):
        self.x_data = x_data.view(-1,1,28,28)
        self.y_data = y_data
        self.y_len = self.y_data.shape[0]

    def __getitem__(self, index):
        return self.x_data[index], self.y_data[index]

    def __len__(self):
        return self.y_len
class Encoder(nn.Module):
    def __init__(self):
        super(Encoder, self).__init__()

        self.features = nn.Sequential(

            # size (1,28,28) -> (32,13,13)
            nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, stride=1),
            nn.ReLU(),
            # nn.LeakyReLU(0.2),
            nn.MaxPool2d(2),

            # size (32,13,13) -> (64,5,5)
            nn.Conv2d(32, 64, 3, 1),
            nn.ReLU(),
            # nn.LeakyReLU(0.2),
            nn.MaxPool2d(2))

        self.classifier = nn.Sequential(
            nn.Linear(64 * 5 * 5, 128))

    def forward(self,x):
        x = self.features(x)
        x = x.view(-1, 64 * 5 * 5)
        x = self.classifier(x)
        # x = F.normalize(x)

        return x
class Decoder(nn.Module):
    def __init__(self):
        super(Decoder, self).__init__()

        self.fc = nn.Sequential(
            nn.Linear(128, 64 * 5 * 5),
            nn.ReLU())

        self.deconv = nn.Sequential(

            # size (64,5,5) -> (32,13,13)
            nn.ConvTranspose2d(in_channels=64, out_channels=32, kernel_size=5, stride=2, bias=False),
            # nn.BatchNorm2d(128),
            nn.ReLU(),
            # nn.LeakyReLU(0.2, inplace=True),
            # nn.Dropout(0.3),

            # size (32,13,13) -> (1,28,28)
            nn.ConvTranspose2d(32, 1, kernel_size=4, stride=2, bias=False),
            # nn.BatchNorm2d(64),
            nn.ReLU(True)
            # nn.LeakyReLU(0.2, inplace=True),
            # nn.Dropout(0.3),
                        )

    def forward(self, x):
        # print('dec')
        # print('input ',x.size())
        x = self.fc(x)
        x = x.view(-1, 64, 5, 5)
        x = self.deconv(x)
        return x
class Lincls(nn.Module):
    def __init__(self):
        super(Lincls, self).__init__()

        self.features = nn.Sequential(

            # size (1,28,28) -> (32,13,13)
            nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, stride=1),
            nn.ReLU(),
            # nn.LeakyReLU(0.2),
            nn.MaxPool2d(2),

            # size (32,13,13) -> (64,5,5)
            nn.Conv2d(32, 64, 3, 1),
            nn.ReLU(),
            # nn.LeakyReLU(0.2),
            nn.MaxPool2d(2))

        self.classifier = nn.Sequential(
            nn.Linear(64 * 5 * 5, 128),
            nn.ReLU(),

            nn.Linear(128,64),
            nn.ReLU(),

            nn.Linear(64,10))

    def forward(self,x):
        x = self.features(x)
        x = x.view(-1, 64 * 5 * 5)
        x = self.classifier(x)
        # x = F.normalize(x)

        return x

def Class_imbal(raw_datasets,classes,mj_class,imbal_ratio):
    all_x = []

    #loader에서 데이터 빼오는 부분
    for batch_idx, (data, target) in enumerate(raw_datasets):

        x = data[0]
        all_x.append(x)

    # all_x = torch.cat(all_x,0)
    all_x = torch.tensor([tensor.numpy() for tensor in all_x])
    labels = raw_datasets.targets[:]

    # 빼온 데이터로 imbalance 상황 만드는 부분
    sum_mi_x = []
    sum_mi_labels = []

    for i in classes:
        # mj_sample_size = int(mj_num)

        if i == mj_class :
            mj_sample_size = int(len(all_x[labels == i]))

            mj_x = all_x[labels == i][:mj_sample_size]
            mj_labels = labels[labels== i][:mj_sample_size]

        else :
            len_data = len(all_x[labels == i])
            mi_sample_size = int(len_data * imbal_ratio)

            np.random.choice(42)
            shuffle = np.random.choice(len_data,mi_sample_size,replace=False)

            mi_x = all_x[labels== i][shuffle]
            mi_labels = labels[labels== i][shuffle]

            sum_mi_x.append(mi_x)
            sum_mi_labels.append(mi_labels)

    sum_mi_x = torch.cat(sum_mi_x, dim=0)
    sum_mi_labels = torch.cat(sum_mi_labels, dim=0)

    imbal_x = torch.cat([mj_x, sum_mi_x], dim=0)
    imbal_label = torch.cat([mj_labels, sum_mi_labels], dim=0)

    print('Samling Done')

    return imbal_x, imbal_label
def Deep_train(encoder,decoder,lr_,epochs,batch_size,train_x,train_y,train_loader):

    criterion = nn.MSELoss()
    criterion = criterion.to(device)

    enc_optim = torch.optim.Adam(encoder.parameters(), lr=lr_)
    dec_optim = torch.optim.Adam(decoder.parameters(), lr=lr_)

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

            # 2-1  : 전체 class(MJ, MI 포함) 중 한개 랜덤 선택
            np.random.seed(42)
            random_label = np.random.choice(10, 1)
            x_choice = train_x[train_y == int(random_label)]
            y_choice = train_y[train_y == int(random_label)]

            # 2-2
            x_chocie_len = len(x_choice)
            sample_size = min(x_chocie_len, batch_size)

            np.random.seed(42)
            shuffle = np.random.choice(list(range(len(x_choice))), sample_size, replace=False).astype(int) # replace=False -> 비복원추출

            x_sample = x_choice[shuffle] # x_chocie 최대 batch_size까지만 순서 섞어서 추출
            y_sample = y_choice[shuffle] # y_chocie 최대 batch_size까지만 순서 섞어서 추출

            x_sample_len = len(x_sample)

            x_sample_minus = np.arange(1, x_sample_len)
            change_order = np.append(x_sample_minus, 0)

            # x_sample_new -> x_sample에서 순서를 한 개씩 민 거, loss 계산용으로 encoder에 들어가기 전에 따로 만들어 둔 것
            x_sample_new = (x_sample[[change_order], :])
            x_sample_new = x_sample_new.reshape(x_sample_new.shape[1], x_sample_new.shape[0], x_sample_new.shape[2],
                                                x_sample_new.shape[3])

            x_sample_new = torch.Tensor(x_sample_new)
            x_sample_new = x_sample_new.to(device)

            # encode xclass to feature space
            x_sample = torch.Tensor(x_sample)
            x_sample = x_sample.to(device)
            x_sample = x_sample.reshape(x_sample.shape[0], 1, x_sample.shape[1], x_sample.shape[2])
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
    torch.save(encoder.state_dict(), f'C:/Users/com/Desktop/pytorch/model/save/weak_imbalance/DeepSMOTE/signal/encoder/Trained_enc.pth')
    torch.save(decoder.state_dict(), f'C:/Users/com/Desktop/pytorch/model/save/weak_imbalance/DeepSMOTE/signal/decoder/Trained_dec.pth')

    # return x,x_hat,x_sample_new,x_sample_hat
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
def Generate_imbal_testset(raw_datasets,classes,mj_class,imbal_ratio):
    all_x = []

    #loader에서 데이터 빼오는 부분
    for batch_idx, (data, target) in enumerate(raw_datasets):

        x = data[0]

        all_x.append(x)

    all_x = torch.cat(all_x,0)
    all_x = all_x.reshape(-1, 28, 28)

    labels = raw_datasets.targets[:]

    #빼온 데이터로 imbalance 상황 만드는 부분
    sum_mi_x = []
    sum_mi_labels = []

    for i in classes:
        if i == mj_class :
            mj_sample_size = len(all_x[labels == i])

            mj_x = all_x[labels == i][:mj_sample_size]
            mj_labels = labels[labels== i][:mj_sample_size]

        else :
            len_data = len(labels[labels == i])
            mi_sample_size = int(len_data * imbal_ratio)

            np.random.seed(42)
            shuffle = np.random.choice(len_data,mi_sample_size,replace=False)

            mi_x = all_x[labels== i][shuffle]
            mi_labels = labels[labels== i][shuffle]

            sum_mi_x.append(mi_x)
            sum_mi_labels.append(mi_labels)

    sum_mi_x = torch.cat(sum_mi_x, dim=0)
    sum_mi_labels = torch.cat(sum_mi_labels, dim=0)

    imbal_x = torch.cat([mj_x, sum_mi_x], dim=0)
    imbal_label = torch.cat([mj_labels, sum_mi_labels], dim=0)

    print('Samling Done')

    return imbal_x, imbal_label
def Agumentation(encoder,decoder,train_x,train_y,enc_type,dec_type,generated_num,k,mj_class):
    train_x = train_x.reshape(train_x.shape[0],1,train_x.shape[1],train_x.shape[2])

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
    labels = [0,1,2,3,4,5,6,7,8,9]
    label_num = []

    #생성되는 x,y 저장0
    generated_x = []
    generated_y = []

    with torch.no_grad():
        for i in range(len(labels)):
            label = np.where(train_y == labels[i])
            num = len(label[0])
            label_num.append(num)

        for i in range(len(labels)):
            if i != mj_class:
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

    total_generated_x = total_generated_x.reshape(total_generated_x.shape[0], total_generated_x.shape[2], total_generated_x.shape[3])
    # train_x = train_x.reshape(train_x.shape[0], -1)

    return total_generated_x,total_generated_y
def Classification(Tr_x, Tr_y, Te_x, Te_y, Lincls_ep):
    Lincls_tr_set, Lincls_te_set = Deep_Mnist_Custom_Data(Tr_x, Tr_y), Deep_Mnist_Custom_Data(Te_x, Te_y)
    Lincls_tr_loader, Lincls_te_loader = DataLoader(Lincls_tr_set, batch_size=64, shuffle=True), DataLoader(
        Lincls_te_set, batch_size=32, shuffle=True)

    Lincls_ = Lincls().to(device)

    confusion, precision, recall, f1 = Cnn.train_eval(Lincls_tr_loader, Lincls_te_loader, Lincls_, 1e-4, Lincls_ep)

    perform = [precision, recall, f1]

    Perform_Result.append(perform)
    Confusion_Result.append(confusion)
    total_end_time = time.time() - exper_start_time
    print('1회 실험 소요된 시간 ... : {:.2f}'.format(total_end_time))


device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
warnings.filterwarnings(action='ignore') #userwarning 감추기

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))])

Tr_mnist = datasets.MNIST('./', train=True, download=True, transform=transform)
Te_mnist = datasets.MNIST('./', train=False, download=True, transform=transform)

Tr_x, Tr_y = Class_imbal(Tr_mnist,classes,0,1/50)
Deep_trainset = Deep_Mnist_Custom_Data(Tr_x,Tr_y)
Deep_trainloder = DataLoader(Deep_trainset, batch_size=64, shuffle=True)

Te_x, Te_y = Generate_imbal_testset(Te_mnist,classes,1,1/100)

'# Deepsmote Train'
Enc = Encoder().to(device)
Dec = Decoder().to(device)

Deep_train(Enc, Dec, 1e-4, 2, 64, Tr_x, Tr_y, Deep_trainloder)

'# Augmentation'
enc_model = 'Trained_enc.pth'
dec_model = 'Trained_dec.pth'

G_x, G_y = Agumentation(Enc, Dec, Tr_x, Tr_y, enc_model,dec_model,100,5, mj_class=1)

Sum_tr_x, Sum_tr_y = np.concatenate((Tr_x,G_x)), np.concatenate((Tr_y,G_y))
Sum_tr_x, Sum_tr_y = torch.FloatTensor(Sum_tr_x), torch.LongTensor(Sum_tr_y)

'# Liner Classification'
Lincls_tr_set, Lincls_te_set = Deep_Mnist_Custom_Data(Sum_tr_x, Sum_tr_y), Deep_Mnist_Custom_Data(Te_x, Te_y)
Lincls_tr_loader, Lincls_te_loader = DataLoader(Lincls_tr_set, batch_size=64, shuffle=True), DataLoader(Lincls_te_set, batch_size=32, shuffle=True)

Lincls_ = Lincls().to(device)

confusion, precision, recall, f1 = Cnn.train_eval(Lincls_tr_loader, Lincls_te_loader, Lincls_, 1e-4, Lincls_ep)

perform = [precision, recall, f1]

Perform_Result.append(perform)
Confusion_Result.append(confusion)
total_end_time = time.time() - exper_start_time
print('1회 실험 소요된 시간 ... : {:.2f}'.format(total_end_time))

pre_recall_f1_path = os.path.join('D:\\MoCo\\mnist\\perform\\pre_recall_f1',
                                  self.csv_name)
confusion_path = os.path.join('D:\\MoCo\\mnist\\perform\\confusion',
                              self.csv_name)

Perform_Result = np.array(Perform_Result)
df_1 = pd.DataFrame(Perform_Result)
df_1.to_csv(pre_recall_f1_path, index=False, header=False)

# confusion matrix 저장
Confusion_Result = np.array(Confusion_Result)
Confusion_Result = Confusion_Result.reshape((-1, 10))
df_2 = pd.DataFrame(Confusion_Result)
df_2.to_csv(confusion_path, index=False, header=False)


pre_recall_f1_path = os.path.join('D:\\MoCo\\mnist\\perform\\pre_recall_f1',self.csv_name)
confusion_path = os.path.join('D:\\MoCo\\mnist\\perform\\confusion',self.csv_name)

Perform_Result = np.array(Perform_Result)
df_1 = pd.DataFrame(Perform_Result)
df_1.to_csv(pre_recall_f1_path, index=False, header=False)

# confusion matrix 저장
Confusion_Result = np.array(Confusion_Result)
Confusion_Result = Confusion_Result.reshape((-1, 10))
df_2 = pd.DataFrame(Confusion_Result)
df_2.to_csv(confusion_path, index=False, header=False)



def Generate_imbal_testset(raw_datasets,classes,mj_class,imbal_ratio):
    all_x = []

    #loader에서 데이터 빼오는 부분
    for batch_idx, (data, target) in enumerate(raw_datasets):

        x = data[0]

        all_x.append(x)

    all_x = torch.cat(all_x,0)
    all_x = all_x.reshape(-1, 28, 28)

    labels = raw_datasets.targets[:]

    #빼온 데이터로 imbalance 상황 만드는 부분
    sum_mi_x = []
    sum_mi_labels = []

    for i in classes:
        if i == mj_class :
            mj_sample_size = len(all_x[labels == i])

            mj_x = all_x[labels == i][:mj_sample_size]
            mj_labels = labels[labels== i][:mj_sample_size]

        else :
            len_data = len(labels[labels == i])
            mi_sample_size = int(len_data * imbal_ratio)

            np.random.seed(42)
            shuffle = np.random.choice(len_data,mi_sample_size,replace=False)

            mi_x = all_x[labels== i][shuffle]
            mi_labels = labels[labels== i][shuffle]

            sum_mi_x.append(mi_x)
            sum_mi_labels.append(mi_labels)

    sum_mi_x = torch.cat(sum_mi_x, dim=0)
    sum_mi_labels = torch.cat(sum_mi_labels, dim=0)

    imbal_x = torch.cat([mj_x, sum_mi_x], dim=0)
    imbal_label = torch.cat([mj_labels, sum_mi_labels], dim=0)

    print('Samling Done')

    return imbal_x, imbal_label


def AUROC(train_loader, test_loader):
    clf = OneVsRestClassifier(GaussianNB())

    '# Train -----------------------------------------------------------------------------------------------------------'
    x_train = []
    y_train = []

    for data in train_loader:
        x, y = data[0], data[1]

        x_train.append(x)
        y_train.append(y)

    for i in range(len(x_train)):
        x_train[i] = x_train[i].detach().cpu().numpy().reshape(-1, 100)

    for i in range(len(y_train)):
        y_train[i] = y_train[i].detach().cpu().numpy().reshape(-1)

    x_train = np.concatenate(x_train)
    y_train = np.concatenate(y_train)

    clf.fit(x_train, y_train)

    '# Test -----------------------------------------------------------------------------------------------------------'
    x_test = []
    y_test = []

    for data in test_loader:
        x, y = data[0], data[1]

        x_test.append(x)
        y_test.append(y)

    for i in range(len(x_test)):
        x_test[i] = x_test[i].detach().cpu().numpy().reshape(-1,100)

    for i in range(len(y_test)):
        y_test[i] = y_test[i].detach().cpu().numpy().reshape(-1)

    x_test = np.concatenate(x_test)
    y_test = np.concatenate(y_test)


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




