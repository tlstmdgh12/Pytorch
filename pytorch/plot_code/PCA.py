import model.structure.CNN as Cnn
import model.structure.DeepSMOTE as Deep
import load.Data_load as load
import collections
import torch
import torch.nn as nn
from sklearn import decomposition
from torch.utils.data import TensorDataset
import numpy as np
from sklearn.neighbors import NearestNeighbors
from torchsummary import summary
import pandas as pd
import time
import os
import matplotlib.pyplot as plt
torch.cuda.empty_cache() #gpu 캐시 데이터 삭제 - gpu out-of-memory 해결
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

#PCA code ------------------------------------------------------------------------------------------------------

def ex_Train_plot_save(encoder, decoder, epochs, batch_size, train_x, train_y, train_loader):
    criterion = nn.MSELoss()
    criterion = criterion.to(device)

    enc_optim = torch.optim.Adam(encoder.parameters(), lr=0.0005)
    dec_optim = torch.optim.Adam(decoder.parameters(), lr=0.0005)

    # enc_optim = torch.optim.Adam(encoder.parameters(), lr=learing_rate, betas=(0.5, 0.999))
    # dec_optim = torch.optim.Adam(decoder.parameters(), lr=learing_rate, betas=(0.5, 0.999))

    for epoch in range(epochs):
        sum_loss = 0.0
        mse_loss = 0.0
        mse2_loss = 0.0  # discr -> discriminator

        # train for one epoch -- set nets to train mode
        encoder.train()
        decoder.train()

        # latent 저장용 리스트
        if epoch % 5 == 0:
            # print(epoch)
            z_ = []

        '# x shape = (batch size,1,signal_len,1)'
        for x, y in train_loader:
            encoder.zero_grad()
            decoder.zero_grad()
            x, y = x.to(device), y.to(device)  # x = (batch,1,signal_len,1)
            y_numpy = y.detach().cpu().numpy()
            # y_numpy = y.detach().numpy() 이걸로 해도 노상관 detach 의미 정확히 알기

            '#1 Recon.Loss -------------------------------------------------------------------------------------------------'

            z = encoder(x)

            # latent를 저장하기 위한 코드
            # if epoch == epochs-1:
            #     print(epoch)
            #     z_.append(z.detach())

            if epoch % 5 == 0:
                z_.append(z.detach())

            x_hat = decoder(z)

            mse = criterion(x_hat, x)

            '#2 Shuffle Recon.Loss -------------------------------------------------------------------------------------------------'

            # 2-1 0~6(정상과 이상 모두 포함)까지의 label 중 한개 랜덤 선택
            random_label = np.random.choice(7, 1)
            x_choice = Train_x[Train_y == random_label]
            y_choice = Train_y[Train_y == random_label]

            # 2-2
            x_chocie_len = len(x_choice)
            sample_size = min(x_chocie_len, batch_size)  # 100 -> batch_size
            shuffle = np.random.choice(list(range(len(x_choice))), sample_size, replace=False).astype(
                int)  # replace=False -> 비복원추출

            x_sample = x_choice[shuffle]  # x_chocie 최대 100개만 순서 섞어서 추출
            y_sample = y_choice[shuffle]  # y_chocie 최대 100개만 순서 섞어서 추출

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
            print(
                'Epoch: {} \tSum Loss: {:.3f} \tmse loss: {:.3f} \tmse2 loss: {:.3f}'.format(epoch, sum_loss, mse_loss,
                                                                                             mse2_loss))

        # latent 저장

        # z_ = z_.detach().cpu().numpy()
        # np.save('C:/Users/com/Desktop/pytorch/latent/latent_{}.npy'.format(epoch), z_)

        # best model 저장
        # if sum_loss < save_loss :
        if epoch % 5 == 0:
            z_cat = torch.cat(z_, dim=0)
            z_cat = z_cat.detach().cpu().numpy()
            np.save('C:/Users/com/Desktop/pytorch/latent/latent_{}.npy'.format(epoch), z_cat)

    # # encoder, decoder 저장
    # torch.save(encoder.state_dict(), 'C:/Users/com/Desktop/pytorch/model/save/weak_imbalance/DeepSMOTE/signal/encoder/enc_{}.pth'.format(epoch))
    # torch.save(decoder.state_dict(), 'C:/Users/com/Desktop/pytorch/model/save/weak_imbalance/DeepSMOTE/signal/decoder/dec_{}.pth'.format(epoch))
    #
    print('finish')

    # return z_cat

## PCA
def PCA(latent_type):

    # latent 경로 설정
    os.chdir('C:/Users/com/Desktop/pytorch/latent')
    path = os.getcwd()
    latent_path = os.path.join(path, latent_type)
    # latent_path = os.path.join(path, 'latent_9.npy')

    latent = np.load(latent_path)
    # latent = np.load('C:/Users/com/Desktop/pytorch/latent/latent_2.npy')

    # pca 차원 수 지정
    pca = decomposition.PCA(n_components=2)

    # X에 오리지널 데이터 넣기
    sklearn_pca_x = pca.fit_transform(latent)

    print(pca.explained_variance_ratio_)

    plt.figure(figsize=(20, 10))
    plt.scatter(sklearn_pca_x[:, 0], sklearn_pca_x[:, 1], marker='o', c=Train_y, s=60, alpha=0.8, edgecolor='k')

    plt.ioff()
    plt.savefig('C:/Users/com/Desktop/pytorch/latent/plot/PCA/{}.png'.format(latent_type) )
    plt.close()

Major_x,Major_y=load.ONE_sample_Read('D:/Data/signal_data/array/normalization/10240')

Major_x = Major_x[:4800]
Major_y = Major_y[:4800]

# minor 로드 / sample 갯수 10240 - (4850/3000), 5120 - (9700/6000), 2560 -(19400/12000)
S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y=load.ONE_mi_sample_Read('D:/Data/signal_data/csv/normalization/10240',1,48,48*2,10240,42) #97,3

Train_x, Train_y, Test_x, Test_y = Cnn.One_all_data_split(Major_x, Major_y, S_Minor_x, S_Minor_y, W_Minor_x, W_Minor_y,7, 7, 1)

ex_Train_plot_save(encoder, decoder, 191, 32, Train_x, Train_y, train_loader)

PCA('latent_1.npy')
PCA('latent_2.npy')
PCA('latent_3.npy')
PCA('latent_4.npy')
PCA('latent_5.npy')
PCA('latent_10.npy')
PCA('latent_20.npy')
PCA('latent_30.npy')
PCA('latent_40.npy')
PCA('latent_50.npy')
PCA('latent_60.npy')
PCA('latent_70.npy')
PCA('latent_80.npy')
PCA('latent_90.npy')
PCA('latent_100.npy')
PCA('latent_110.npy')
PCA('latent_120.npy')
PCA('latent_130.npy')
PCA('latent_140.npy')
PCA('latent_150.npy')
PCA('latent_160.npy')
PCA('latent_170.npy')
PCA('latent_180.npy')
PCA('latent_190.npy')

print('finish')