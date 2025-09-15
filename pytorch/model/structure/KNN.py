import model.structure.CNN as Cnn
import model.structure.DeepSMOTE as Deep
import load.Data_load as load
import collections
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset
import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.neighbors import KNeighborsClassifier
from torchsummary import summary
import pandas as pd
import time
import os
import matplotlib.pyplot as plt
torch.cuda.empty_cache() #gpu 캐시 데이터 삭제 - gpu out-of-memory 해결
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

Major_x,Major_y=load.ONE_sample_Read('D:/Data/signal_data/array/normalization/10240')

Major_x = Major_x[:4800]
Major_y = Major_y[:4800]

np.random.shuffle(Major_x)

# minor 로드 / sample 갯수 10240 - (4850/3000), 5120 - (9700/6000), 2560 -(19400/12000)
S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y=load.ONE_mi_sample_Read('D:/Data/signal_data/csv/normalization/10240',1,48,48*2,10240,42) #97,3

Train_x, Train_y, Test_x, Test_y = Cnn.One_all_data_split(Major_x, Major_y, S_Minor_x, S_Minor_y, W_Minor_x, W_Minor_y,7, 7, 1)

# trainset,testset,train_loader,test_loader = Cnn.OneD_Data_loader(Train_x,Train_y,Test_x,Test_y,16,32,1)
trainset, train_loader = Cnn.OneD_Data_trainloader(Train_x, Train_y, 32, 1)



classifier = KNeighborsClassifier(n_neighbors = 5)
classifier.fit(Train_x, Train_y)

Pred_Train_Y = classifier.predict(Train_x)

minor_index = np.where(Pred_Train_Y==4)[0]

