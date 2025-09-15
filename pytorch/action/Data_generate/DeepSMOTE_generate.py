import model.structure.CNN as Cnn
import model.structure.DeepSMOTE as Deep
import load.Data_load as load
import collections
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset
import numpy as np
from sklearn.neighbors import NearestNeighbors
from torchsummary import summary
import time
import os
import gc
gc.collect()
torch.cuda.empty_cache() #gpu 캐시 데이터 삭제 - gpu out-of-memory 해결
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

'#1 Data load-------------------------------------------------------------------------------------------------------------'

# major 로드 / 10240 - 총 4800개
Major_x,Major_y=load.ONE_sample_Read('D:/Data/signal_data/array/normalization/10240')

Major_x = Major_x[:10]
Major_y = Major_y[:10]

# minor 로드 / sample 갯수 10240 - (4850/3000), 5120 - (9700/6000), 2560 -(19400/12000)
S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y=load.ONE_mi_sample_Read('D:/Data/signal_data/csv/normalization/10240',1,10,10*2,10240,42) #97,3

Train_x, Train_y, Test_x, Test_y = Cnn.One_all_data_split(Major_x, Major_y, S_Minor_x, S_Minor_y, W_Minor_x, W_Minor_y, 7, 7,1)


'#2 Train DeepSMOTE---------------------------------------------------------------------------------------------------------------'

encoder = Deep.Encoder4().to(device)
decoder = Deep.Decoder4().to(device)

# trainset,testset,train_loader,test_loader = Cnn.OneD_Data_loader(Train_x,Train_y,Test_x,Test_y,16,32,1)
trainset, train_loader = Cnn.OneD_Data_trainloader(Train_x, Train_y, 32, 1)

next(iter(train_loader))

# epochs,batch_size,train_x,train_y,train_loader - deepsmote train과 모델 save할때만 씀
x,x_hat,x_sample_new,x_sample_hat = Deep.Train_save(encoder,decoder,0.0005,5,32,Train_x,Train_y,train_loader,0.8)

'#3 Augmentation(by deepsmote)-------------------------------------------------------------------------------------------'

encoder = Deep.Encoder4().to(device)
decoder = Deep.Decoder4().to(device)

#클래스 별로 전체 train data를 한번에 input으로 하여 데이터 generate 진행
G_x1,G_y1 = Deep.Agumentation(encoder,decoder,Train_x,Train_y,'enc_100.pth','dec_100.pth',1200)
G_x2,G_y2 = Deep.Agumentation(encoder,decoder,Train_x,Train_y,'enc_100.pth','dec_100.pth',1200)
G_x3,G_y3 = Deep.Agumentation(encoder,decoder,Train_x,Train_y,'enc_100.pth','dec_100.pth',1200)
G_x4,G_y4 = Deep.Agumentation(encoder,decoder,Train_x,Train_y,'enc_100.pth','dec_100.pth',1100)

G_x = np.concatenate((G_x1,G_x2,G_x3,G_x4))
G_y = np.concatenate((G_y1,G_y2,G_y3,G_y4))

np.save('D:/Data/signal_data/array/generated/medium_imbalance/DeepSMOTE/G_x.npy', G_x)
np.save('D:/Data/signal_data/array/generated/medium_imbalance/DeepSMOTE/G_y.npy', G_y)

print('finish')







