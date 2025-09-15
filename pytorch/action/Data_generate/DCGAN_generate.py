import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import os
import pandas as pd
import time
import os.path
import glob
import PIL
from torch.utils.data import DataLoader
# from torchvision.datasets import ImageFolder
# from torchvision.utils import make_grid
import matplotlib.pyplot as plt
import random
import math
import gc
from sklearn.preprocessing import MaxAbsScaler
from sklearn.preprocessing import MinMaxScaler
import load.Data_load as load
from torchsummary import summary
import model.structure.DCGAN as dc
#OverflowError: cannot serialize a bytes object larger than 4 GiB
#pickle.dump(d, open("file", 'w'), protocol=4)
#RuntimeError: CUDA out of memory 해결방안
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
torch.cuda.empty_cache() #gpu 캐시 데이터 삭제 - gpu out-of-memory 해결

#DCGAN은 Class별로 학습하여 모델저장
dc.Save_model_img('SB',96,10240,32,2,42)
a = dc.Train_plot('SB',96,10240,32,2,42)
dc.Save_model_img('SI',96,10240,32,40,42)
dc.Save_model_img('SOD',96,10240,32,40,42)

dc.Save_model_img('WB',96*2,10240,64,40,42)
dc.Save_model_img('WI',96*2,10240,64,40,42)
dc.Save_model_img('WOD',96*2,10240,64,40,42)

#저장된 모델(Generator)로 fake data 생성
dc.Save_csv(4800,'SB','dcgan_netG_21.pth')
dc.Generate_data(4800,'SB','dcgan_netG_21.pth')

dc.Save_csv(4800,'SI','dcgan_netG_21.pth')
dc.Save_csv(4800,'SOD','dcgan_netG_16.pth')

dc.Save_csv(4800,'WB','dcgan_netG_18.pth')
dc.Save_csv(4800,'WI','dcgan_netG_18.pth')
dc.Save_csv(4800,'WOD','dcgan_netG_20.pth')

#G로 생성된 csv파일 불러오기
G_x, G_y = load.G_ONE_Imbal_class_Read('C:/Users/com/Desktop/pytorch/generated_csv/DCGAN',4800)

#csv to numpy로 save
np.save('D:/Data/signal_data/array/generated/weak_imbalance/dcgan/G_x.npy', G_x)
np.save('D:/Data/signal_data/array/generated/weak_imbalance/dcgan/G_y.npy', G_y)
print('finish')


# G_x,G_y= load.G_Folder_data_Read('C:/Users/com/Desktop/pytorch/generated_csv/DCGAN/SB',4800,1)
# G_SI_x,G_SI_y = load.G_Folder_data_Read('C:/Users/com/Desktop/pytorch/generated_csv/BAGAN/SI',4800,2)
# G_SOD_x,G_SOD_y = load.G_Folder_data_Read('C:/Users/com/Desktop/pytorch/generated_csv/BAGAN/SOD',4800,3)
# G_WB_x,G_WB_y = load.G_Folder_data_Read('C:/Users/com/Desktop/pytorch/generated_csv/BAGAN/WB',4800,4)
# G_WI_x,G_WI_y = load.G_Folder_data_Read('C:/Users/com/Desktop/pytorch/generated_csv/BAGAN/WI',4800,5)
# G_WOD_x,G_WOD_y = load.G_Folder_data_Read('C:/Users/com/Desktop/pytorch/generated_csv/BAGAN/WOD',4800,6)


a_numpy = a.numpy().reshape(-1,10240)
a=a.reshape(-1,10240)
ex = a_numpy[3][1024*3:1024*4]

plt.figure(figsize=(18,7))
plt.plot(ex)

plt.show()
print('finish')


G_x = np.load('D:/Data/signal_data/array/generated/strong_imbalance/Standard_SMOTE/G_x.npy')
ex1= G_x[3000][1024*5:1024*6]

plt.figure(figsize=(18,7))
plt.plot(ex1)
