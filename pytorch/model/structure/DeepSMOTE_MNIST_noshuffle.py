import collections
import torch
import torch.nn as nn
import pandas as pd
from torch.utils.data import TensorDataset
import numpy as np
from sklearn.neighbors import NearestNeighbors
from torchsummary import summary
import time
import os
import model.structure.CNN as Cnn
import model.structure.DeepSMOTE as Deep
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

#size (batch size, 1, 28, 28) -> (batch,300) -> (batch size, 1, 28, 28)
class Encoder(nn.Module):
    def __init__(self):
        super(Encoder, self).__init__()

        # convolutional filters, work excellent with image data
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=64, kernel_size=4, stride=2, padding=1, bias=False),
            # nn.ReLU(True),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(64, 64 * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(64 * 2),
            # nn.ReLU(True),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(64 * 2, 64* 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(64 * 4),
            # nn.ReLU(True),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(64 * 4, 64 * 8, 4, 2, 1, bias=False),
            # 3d and 32 by 32
            # nn.Conv2d(self.dim_h * 4, self.dim_h * 8, 4, 1, 0, bias=False),
            nn.BatchNorm2d(64 * 8),  # 40 X 8 = 320
            # nn.ReLU(True),
            nn.LeakyReLU(0.2, inplace=True))
        # nn.Conv2d(self.dim_h * 8, 1, 2, 1, 0, bias=False))
        # nn.Conv2d(self.dim_h * 8, 1, 4, 1, 0, bias=False))
        # final layer is fully connected

        self.fc = nn.Linear(64* (2 ** 3), 300)

    def forward(self, x):
        # print('enc')
        # print('input ',x.size()) #torch.Size([100, 3,32,32])
        x = self.conv(x)

        x = x.squeeze()
        # print('aft squeeze ',x.size()) #torch.Size([128, 320])
        # aft squeeze  torch.Size([100, 320])
        x = self.fc(x)
        # print('out ',x.size()) #torch.Size([128, 20])
        ### out  torch.Size([batch_size, 300])########
        return x
class Decoder(nn.Module):
    def __init__(self):
        super(Decoder, self).__init__()
        # first layer is fully connected
        self.fc = nn.Sequential(
            nn.Linear(300, 64 * 8 * 7 * 7),
            nn.ReLU())

        # deconvolutional filters, essentially inverse of convolutional filters
        self.deconv = nn.Sequential(

            nn.ConvTranspose2d(64 * 8, 64 * 4, 4),
            nn.BatchNorm2d(64 * 4),
            nn.ReLU(True),

            nn.ConvTranspose2d(64 * 4, 64 * 2, 4),
            nn.BatchNorm2d(64 * 2),
            nn.ReLU(True),

            nn.ConvTranspose2d(64 * 2, 1, 4, stride=2),
            # nn.Sigmoid())
            nn.Tanh())

    def forward(self, x):
        # print('dec')
        # print('input ',x.size())
        x = self.fc(x)
        x = x.view(-1, 64 * 8, 7, 7)
        x = self.deconv(x)
        return x

class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()

        # convolutional filters, work excellent with image data
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=64, kernel_size=4, stride=2, padding=1, bias=False),
            # nn.ReLU(True),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(64, 64 * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(64 * 2),
            # nn.ReLU(True),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(64 * 2, 64* 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(64 * 4),
            # nn.ReLU(True),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(64 * 4, 64 * 8, 4, 2, 1, bias=False),
            # 3d and 32 by 32
            # nn.Conv2d(self.dim_h * 4, self.dim_h * 8, 4, 1, 0, bias=False),
            nn.BatchNorm2d(64 * 8),  # 40 X 8 = 320
            # nn.ReLU(True),
            nn.LeakyReLU(0.2, inplace=True))
        # nn.Conv2d(self.dim_h * 8, 1, 2, 1, 0, bias=False))
        # nn.Conv2d(self.dim_h * 8, 1, 4, 1, 0, bias=False))
        # final layer is fully connected

        # self.fc = nn.Linear(64* (2 ** 3), 300)
        self.fc = nn.Sequential(

            nn.Linear(512,128),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Linear(128, 10),
            nn.LeakyReLU(0.2, inplace=True)
        )

    def forward(self, x):
        # print('enc')
        # print('input ',x.size()) #torch.Size([100, 3,32,32])
        x = self.conv(x)

        x = x.squeeze()
        # print('aft squeeze ',x.size()) #torch.Size([128, 320])
        # aft squeeze  torch.Size([100, 320])
        x = self.fc(x)
        # print('out ',x.size()) #torch.Size([128, 20])
        ### out  torch.Size([batch_size, 300])########
        return x

#모델 구조 확인
# enc = Encoder().to(device)
# dec = Decoder().to(device)
#
# cnn = CNN().to(device)
#
# summary(enc, input_size=(1,28,28))
# summary(dec, input_size=(1,300))
#
# summary(cnn, input_size=(1,28,28))

def TwoD_Data_loader(Train_X,Train_Y,Test_X,Test_Y,Tr_batch_size,Te_batch_size):
    Train_X = Train_X.reshape(-1, 1, 28,28) #(batch_size,channel,h,w)
    Test_X = Test_X.reshape(-1, 1, 28,28)

    trainset = Cnn.Custom_data(Train_X, Train_Y)
    Train_loader = Cnn.DataLoader(trainset, batch_size=Tr_batch_size, shuffle=True)

    testset = Cnn.Custom_data(Test_X, Test_Y)
    Test_loader = Cnn.DataLoader(testset, batch_size=Te_batch_size, shuffle=True)

    return Train_loader,Test_loader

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

    samples = X_base + np.multiply(np.random.rand(n_to_sample, 1),
                                   X_neighbor - X_base)

    # use 10 as label because 0 to 9 real classes and 1 fake/smoted = 10
    return samples, [cl] * n_to_sample

def dataset(Tr_batch_size,Te_batch_size):
    dtrnimg = 'D:/practice/mnist/data/trn_img/'
    dtrnlab = 'D:/practice/mnist/data/trn_lab/'

    ids = os.listdir(dtrnimg)
    idtri_f = [os.path.join(dtrnimg, image_id) for image_id in ids]

    ids = os.listdir(dtrnlab)
    idtrl_f = [os.path.join(dtrnlab, image_id) for image_id in ids]

    trnimgfile = idtri_f[0]
    trnlabfile = idtrl_f[0]

    dec_x = np.loadtxt(trnimgfile)
    dec_y = np.loadtxt(trnlabfile)

    T_train_x = []
    T_train_y = []

    T_test_x = []
    T_test_y = []

    for i in range(10):
        x_choice = dec_x[dec_y == i]
        y_choice = dec_y[dec_y == i]

        shuffle = np.random.choice(list(range(len(x_choice))), len(x_choice), replace=False).astype(int)  # replace=False -> 비복원추출

        x_choice_suffle = x_choice[shuffle]

        mj_tr_size = int((len(x_choice_suffle) / 10) * 7)

        train_x = x_choice_suffle[:mj_tr_size]
        train_y = y_choice[:mj_tr_size]

        test_x = x_choice_suffle[mj_tr_size:]
        test_y = y_choice[mj_tr_size:]

        T_train_x.append(train_x)
        T_train_y.append(train_y)

        T_test_x.append(test_x)
        T_test_y.append(test_y)

    Train_x =np.concatenate((T_train_x[0],T_train_x[1],T_train_x[2],T_train_x[3],T_train_x[4],T_train_x[5],T_train_x[6],T_train_x[7],T_train_x[8],T_train_x[9]), axis=0)
    Train_y =np.concatenate((T_train_y[0],T_train_y[1],T_train_y[2],T_train_y[3],T_train_y[4],T_train_y[5],T_train_y[6],T_train_y[7],T_train_y[8],T_train_y[9]), axis=0)

    Test_x =np.concatenate((T_test_x[0],T_test_x[1],T_test_x[2],T_test_x[3],T_test_x[4],T_test_x[5],T_test_x[6],T_test_x[7],T_test_x[8],T_test_x[9]), axis=0)
    Test_y =np.concatenate((T_test_y[0],T_test_y[1],T_test_y[2],T_test_y[3],T_test_y[4],T_test_y[5],T_test_y[6],T_test_y[7],T_test_y[8],T_test_y[9]), axis=0)

    train_loader,test_loader = TwoD_Data_loader(Train_x, Train_y,Test_x,Test_y, Tr_batch_size,Te_batch_size)

    return Train_x, Train_y,Test_x,Test_y, train_loader,test_loader

def Suffle_model_train(learing_rate,epochs,batch_size,train_x,train_y,train_loader):

    criterion = nn.MSELoss()
    criterion = criterion.to(device)

    encoder = Encoder().to(device)
    decoder = Decoder().to(device)

    enc_optim = torch.optim.Adam(encoder.parameters(), lr=learing_rate)
    dec_optim = torch.optim.Adam(decoder.parameters(), lr=learing_rate)

    enc_optim = torch.optim.Adam(encoder.parameters(), lr=0.0005)
    dec_optim = torch.optim.Adam(decoder.parameters(), lr=0.0005)

    for epoch in range(epochs):
        sum_loss = 0.0
        mse_loss = 0.0
        mse2_loss = 0.0

        encoder.train()
        decoder.train()

        for images, labs in train_loader:
            encoder.zero_grad()
            decoder.zero_grad()

            images, labs = images.to(device), labs.to(device)
            labs_numpy = labs.detach().cpu().numpy() #labsn -> labs_numpy

            '#1 Recon.Loss -------------------------------------------------------------------------------------------------'

            z_hat = encoder(images)
            x_hat = decoder(z_hat)

            mse = criterion(x_hat, images)

            '#2 Shuffle Recon.Loss -------------------------------------------------------------------------------------------------'

            random_label = np.random.choice(10, 1) #1~9사이 랜덤
            x_choice = train_x[train_y == random_label]
            y_choice = train_y[train_y == random_label]

            x_chocie_len = len(x_choice)
            sample_size = min(x_chocie_len, batch_size)  # 100 -> batch_size
            shuffle = np.random.choice(list(range(len(x_choice))), sample_size, replace=False).astype(int)  # replace=False -> 비복원추출

            x_sample = x_choice[shuffle]  # x_chocie 최대 100개만 순서 섞어서 추출
            y_sample = y_choice[shuffle]  # y_chocie 최대 100개만 순서 섞어서 추출

            x_sample_len = len(x_sample)

            x_sample_minus = np.arange(1, x_sample_len)  # x_sample_minus
            change_order = np.append(x_sample_minus, 0)

            x_sample_new = (x_sample[[change_order], :])
            x_sample_new = x_sample_new.reshape(x_sample_new.shape[1], x_sample_new.shape[0], 28, 28)

            x_sample_new = torch.Tensor(x_sample_new)
            x_sample_new = x_sample_new.to(device)

            # encode xclass to feature space
            x_sample = torch.Tensor(x_sample)
            x_sample = x_sample.to(device)
            x_sample = x_sample.reshape(x_sample.shape[0], 1, 28, 28)
            x_sample = encoder(x_sample)

            x_sample = x_sample.detach().cpu().numpy()

            z_sample_new = (x_sample[[change_order], :])  # x_sample을 encoder 후 z를 순서 바꿈
            z_sample_new = np.squeeze(z_sample_new)
            # print('xc enc ',xc_enc.shape)

            z_sample_new = torch.Tensor(z_sample_new)
            z_sample_new = z_sample_new.to(device)

            x_sample_hat = decoder(z_sample_new)

            mse2 = criterion(x_sample_hat, x_sample_new)  # 순서

            '# sum loss 계산 --------------------------------------------------------------------------------------------'
            comb_loss = mse2 + mse
            comb_loss.backward()

            enc_optim.step()
            dec_optim.step()

            ##먼가 이상... x.size(0)없어도 될거같은데 ....###############################################
            sum_loss += comb_loss.item() * images.size(0)
            mse_loss += mse.item() * images.size(0)
            mse2_loss += mse2.item() * images.size(0)
            ########################################################################
        sum_loss = sum_loss / len(train_loader)
        mse_loss = mse_loss / len(train_loader)
        mse2_loss = mse2_loss / len(train_loader)

        if epoch % 5 == 0:
            print('Epoch: {} \tSum Loss: {:.3f} \tmse loss: {:.3f} \tmse2 loss: {:.3f}'.format(epoch, sum_loss, mse_loss,mse2_loss))

        # store the best encoder and decoder models
        # here, /crs5 is a reference to 5 way cross validation, but is not
        # necessary for illustration purposes

    torch.save(encoder.state_dict(), 'C:/Users/com/Desktop/pytorch/model/save/deepsmote_mnist/encoder/enc_{}.pth'.format(epoch))
    torch.save(decoder.state_dict(), 'C:/Users/com/Desktop/pytorch/model/save/deepsmote_mnist/decoder/dec_{}.pth'.format(epoch))

def No_Suffle_model_train(learing_rate,epochs,batch_size,train_x,train_y,train_loader):

    criterion = nn.MSELoss()
    criterion = criterion.to(device)

    encoder = Encoder().to(device)
    decoder = Decoder().to(device)

    enc_optim = torch.optim.Adam(encoder.parameters(), lr=learing_rate)
    dec_optim = torch.optim.Adam(decoder.parameters(), lr=learing_rate)

    enc_optim = torch.optim.Adam(encoder.parameters(), lr=0.0005)
    dec_optim = torch.optim.Adam(decoder.parameters(), lr=0.0005)

    for epoch in range(epochs):
        sum_loss = 0.0
        mse_loss = 0.0
        mse2_loss = 0.0

        encoder.train()
        decoder.train()

        for images, labs in train_loader:
            encoder.zero_grad()
            decoder.zero_grad()

            images, labs = images.to(device), labs.to(device)
            labs_numpy = labs.detach().cpu().numpy() #labsn -> labs_numpy

            '#1 Recon.Loss -------------------------------------------------------------------------------------------------'

            z_hat = encoder(images)
            x_hat = decoder(z_hat)

            mse = criterion(x_hat, images)

            '#2 Shuffle Recon.Loss -------------------------------------------------------------------------------------------------'

            random_label = np.random.choice(10, 1) #1~9사이 랜덤
            x_choice = train_x[train_y == random_label]
            y_choice = train_y[train_y == random_label]

            x_chocie_len = len(x_choice)
            sample_size = min(x_chocie_len, batch_size)  # 100 -> batch_size
            shuffle = np.random.choice(list(range(len(x_choice))), sample_size, replace=False).astype(int)  # replace=False -> 비복원추출

            x_sample = x_choice[shuffle]
            y_sample = y_choice[shuffle]

            # x_sample_len = len(x_sample)
            #
            # x_sample_minus = np.arange(1, x_sample_len)  # x_sample_minus
            # change_order = np.append(x_sample_minus, 0)
            #
            # x_sample_new = (x_sample[[change_order], :])
            # x_sample_new = x_sample_new.reshape(x_sample_new.shape[1], x_sample_new.shape[0], 28, 28)
            #
            # x_sample_new = torch.Tensor(x_sample_new)
            # x_sample_new = x_sample_new.to(device)

            # encode xclass to feature space
            x_sample = torch.Tensor(x_sample)
            x_sample = x_sample.to(device)
            x_sample = x_sample.reshape(x_sample.shape[0], 1, 28, 28)
            z_sample = encoder(x_sample)

            # x_sample = x_sample.detach().cpu().numpy()
            #
            # z_sample_new = (x_sample[[change_order], :])  # x_sample을 encoder 후 z를 순서 바꿈
            # z_sample_new = np.squeeze(z_sample_new)
            # # print('xc enc ',xc_enc.shape)
            #
            # z_sample_new = torch.Tensor(z_sample_new)
            # z_sample_new = z_sample_new.to(device)

            x_sample_hat = decoder(z_sample)

            mse2 = criterion(x_sample, x_sample_hat)  # 순서

            '# sum loss 계산 --------------------------------------------------------------------------------------------'
            comb_loss = mse2 + mse
            comb_loss.backward()

            enc_optim.step()
            dec_optim.step()

            ##먼가 이상... x.size(0)없어도 될거같은데 ....###############################################
            sum_loss += comb_loss.item() * images.size(0)
            mse_loss += mse.item() * images.size(0)
            mse2_loss += mse2.item() * images.size(0)
            ########################################################################
        sum_loss = sum_loss / len(train_loader)
        mse_loss = mse_loss / len(train_loader)
        mse2_loss = mse2_loss / len(train_loader)

        if epoch % 5 == 0:
            print('Epoch: {} \tSum Loss: {:.3f} \tmse loss: {:.3f} \tmse2 loss: {:.3f}'.format(epoch, sum_loss, mse_loss,mse2_loss))

        # store the best encoder and decoder models
        # here, /crs5 is a reference to 5 way cross validation, but is not
        # necessary for illustration purposes

    torch.save(encoder.state_dict(), 'C:/Users/com/Desktop/pytorch/model/save/deepsmote_mnist/encoder/enc_{}.pth'.format(epoch))
    torch.save(decoder.state_dict(), 'C:/Users/com/Desktop/pytorch/model/save/deepsmote_mnist/decoder/dec_{}.pth'.format(epoch))

def Agumentation(encoder,decoder,dec_x,dec_y,k):
    dec_x = dec_x.reshape(dec_x.shape[0],1,28,28)

    os.chdir('C:/Users/com/Desktop/pytorch/model/save/deepsmote_mnist/encoder')
    ENC_PATH = os.getcwd()
    # enc_path = os.path.join(ENC_PATH, enc_type)
    enc_path = os.path.join(ENC_PATH, 'enc_49.pth')

    os.chdir('C:/Users/com/Desktop/pytorch/model/save/deepsmote_mnist/decoder')
    DEC_PATH = os.getcwd()
    # dec_path = os.path.join(DEC_PATH, dec_type)
    dec_path = os.path.join(DEC_PATH, 'dec_49.pth')

    encoder.load_state_dict(torch.load(enc_path), strict=False)
    decoder.load_state_dict(torch.load(dec_path), strict=False)

    encoder.eval()
    decoder.eval()

    #각 클래스별 데이터 갯수 확인
    labels = [0,1,2,3,4,5,6,7,8,9]
    label_num = []

    #생성되는 x,y 저장
    generated_x = []
    generated_y = []

    with torch.no_grad():
        for i in range(len(labels)):
            label = np.where(dec_y == labels[i])
            num = len(label[0])
            label_num.append(num)

        for i in range(1,len(labels)):
            xclass, yclass = Get_minor_class(dec_x,dec_y,i)
            xclass = torch.Tensor(xclass)
            xclass = xclass.to(device)
            xclass = encoder(xclass)
            xclass = xclass.detach().cpu().numpy()

            n = (label_num[0] - label_num[i]) # 생성된 샘플 데이터와 원본 데이터를 합산한 데이터의 개수를 원본 major 갯수에 동일하게 하기 위해서
            generated_num = n #생성할 데이터 갯수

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

    total_generated_x = total_generated_x.reshape(total_generated_x.shape[0], -1)
    dec_x = dec_x.reshape(dec_x.shape[0], -1)

    sum_x = np.vstack((total_generated_x, dec_x))
    sum_y = np.hstack((total_generated_y, dec_y))

    return total_generated_x,total_generated_y

















# Suffle_model_train(0.0005,50,64,Train_x,Train_y,train_loader)
#
# encoder = Encoder().to(device)
# decoder = Decoder().to(device)
#
# G_x,G_y = Agumentation(encoder,decoder,Train_x,Train_y,5)
#
# # augmentation
# Sum_Train_x = np.concatenate((Train_x, G_x))
# Sum_Train_y = np.concatenate((Train_y, G_y))
#
# '# Classification ------------------------------------------------------------------------------------------------------'
#
# Cnn_trainloader = Cnn.TwoD_trainloader(Sum_Train_x, Sum_Train_y,64)
#
# # CNN 구조 불러오기
# cnn = CNN().to(device)
#
# confusion, precision, recall, f1 = Cnn.train_eval(Cnn_trainloader, test_loader, cnn, 1e-4, 10)

# Shuffle 들어간 것
def Mnist_shuffled_experiment(exper_epoch):
    total_start_time = time.time()

    Perform_Result = []
    Confusion_Result = []

    encoder = Encoder().to(device)
    decoder = Decoder().to(device)

    for i in range(exper_epoch):
        print(i + 1, " 번째 MINST_DeepSMOTE 현재 실험 진행중입니다 ==============================================================")

        '#1 Deepsmote Train --------------------------------------------------------------------------------------------'

        # Data setting(train,test 나누기 및 deepsmote 학습을 위한 loader 만들기)
        Train_x, Train_y, Test_x, Test_y, train_loader, test_loader = dataset(64, 32)

        #Deespmote train 진행
        Suffle_model_train(0.0005, 50, 64, Train_x, Train_y, train_loader)


        '#2 Augmentation(by deepsmote) ---------------------------------------------------------------------------------'

        # 데이터 생성
        G_x, G_y = Agumentation(encoder, decoder, Train_x, Train_y, 5)

        # augmentation
        Sum_Train_x = np.concatenate((Train_x, G_x))
        Sum_Train_y = np.concatenate((Train_y, G_y))


        '#3 분류 성능 체크 ------------------------------------------------------------------------------------------------'

        # Classification(CNN)용 Data loader
        Cnn_trainloader = Cnn.TwoD_trainloader(Sum_Train_x, Sum_Train_y, 64)

        # CNN 구조 불러오기
        cnn = CNN().to(device)

        # Cnn_trainloader -> augmentaion 후 trainloader / test_loader -> 기존의 주어진 데이터에서 만든 test loader
        confusion, precision, recall, f1 = Cnn.train_eval(Cnn_trainloader, test_loader, cnn, 1e-4, 10)

        perform = [precision, recall, f1]

        Perform_Result.append(perform)
        Confusion_Result.append(confusion)

    # presicison, recall, f1 저장
    Perform_Result = np.array(Perform_Result)
    df_1 = pd.DataFrame(Perform_Result)
    df_1.to_csv('C:/Users/com/Desktop/pytorch/save_performance/DeeSMOTE_MINIST/precision_recall_f1/Perform.csv',
                index=False, header=False)

    total_test_time = time.time() - total_start_time
    print('총 실험 소요된 시간 ... : {:.2f}'.format(total_test_time))

    return Perform_Result, Confusion_Result

def Mnist_No_shuffled_experiment(exper_epoch):
    total_start_time = time.time()

    Perform_Result = []
    Confusion_Result = []

    encoder = Encoder().to(device)
    decoder = Decoder().to(device)

    for i in range(exper_epoch):
        print(i + 1, " 번째 NOshuffle_MINST_DeepSMOTE 현재 실험 진행중입니다 ==============================================================")

        '#1 Deepsmote Train --------------------------------------------------------------------------------------------'

        # Data setting(train,test 나누기 및 deepsmote 학습을 위한 loader 만들기)
        Train_x, Train_y, Test_x, Test_y, train_loader, test_loader = dataset(64, 32)

        #Deespmote train 진행
        No_Suffle_model_train(0.0005, 50, 64, Train_x, Train_y, train_loader)


        '#2 Augmentation(by deepsmote) ---------------------------------------------------------------------------------'

        # 데이터 생성
        G_x, G_y = Agumentation(encoder, decoder, Train_x, Train_y, 5)

        # augmentation
        Sum_Train_x = np.concatenate((Train_x, G_x))
        Sum_Train_y = np.concatenate((Train_y, G_y))


        '#3 분류 성능 체크 ------------------------------------------------------------------------------------------------'

        # Classification(CNN)용 Data loader
        Cnn_trainloader = Cnn.TwoD_trainloader(Sum_Train_x, Sum_Train_y, 64)

        # CNN 구조 불러오기
        cnn = CNN().to(device)

        # Cnn_trainloader -> augmentaion 후 trainloader / test_loader -> 기존의 주어진 데이터에서 만든 test loader
        confusion, precision, recall, f1 = Cnn.train_eval(Cnn_trainloader, test_loader, cnn, 1e-4, 10)

        perform = [precision, recall, f1]

        Perform_Result.append(perform)
        Confusion_Result.append(confusion)

    # presicison, recall, f1 저장
    Perform_Result = np.array(Perform_Result)
    df_1 = pd.DataFrame(Perform_Result)
    df_1.to_csv('C:/Users/com/Desktop/pytorch/save_performance/DeeSMOTE_MINIST/precision_recall_f1/Noshuffle_Perform.csv',
                index=False, header=False)

    total_test_time = time.time() - total_start_time
    print('총 실험 소요된 시간 ... : {:.2f}'.format(total_test_time))

    return Perform_Result, Confusion_Result

Mnist_shuffled_experiment(10)

Mnist_No_shuffled_experiment(10)
'Train 실행 ------------------------------------------------------------------------------------------------'
# NOTsuffle_Model_train(encoder,decoder,200,dec_x,dec_y)
#
# G_x,G_y = Agumentation(encoder,decoder,dec_x,dec_y,5)
#
# #augmentation
# Sum_Train_x = np.concatenate((Train_x, G_x))
# Sum_Train_y = np.concatenate((Train_y, G_y))
#
# #y값 갯수 확인
# print(collections.Counter(G_y))
# print(collections.Counter(dec_y))
# print(collections.Counter(Sum_Train_y))
