import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import numpy as np
import os
import pandas as pd
import time
import os.path
import glob
import PIL
from torch.utils.data import DataLoader
from torchvision.utils import make_grid
from matplotlib import pyplot as plt
import random
import math
import gc
from PIL import Image
from sklearn.preprocessing import MaxAbsScaler
from sklearn.preprocessing import MinMaxScaler
import sub.Data_load as load
import GAN.structure.DCGAN as dcgan
#OverflowError: cannot serialize a bytes object larger than 4 GiB
#pickle.dump(d, open("file", 'w'), protocol=4)
#RuntimeError: CUDA out of memory 해결방안

#토치에서 gpu 사용

#OverflowError: cannot serialize a bytes object larger than 4 GiB
#pickle.dump(d, open("file", 'w'), protocol=4)
#RuntimeError: CUDA out of memory 해결방안pty_cache() #gpu 캐시 데이터 삭제 - gpu out-of-memory 해결
torch.cuda.empty_cache() #gpu 캐시 데이터 삭제 - gpu out-of-memory 해결
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
scaler = MinMaxScaler() # 0~1 정규화

# Data load - class 별로
Spec_Data = np.array(load.Folder_data_Read('D:/spec_1sec/128/spec_vibration/N_40',100)).astype('float32')

# Data load - 전체 class
# Spec_Data = np.array(load.Sub_dir_sample_Read('D:/spec_1sec/128/spec_vibration/',200)).astype('float32')

# 0~1 정규화
for i in range(len(Spec_Data)):
    Spec_Data[i] = scaler.fit_transform(Spec_Data[i])

Spec_Data = Spec_Data.reshape(Spec_Data.shape[0], 1, 128, 128)
trainloader = DataLoader(Spec_Data, batch_size=16, shuffle=True)

#Train GAN (pred_r_img - real을 D가 예측한 output) / 숫자 순서(test_num, epochs, chek_epochs)
g_losses, d_losses, test_img, pred_r_img, pred_t_img = dcgan.Train_GAN(trainloader,Spec_Data,trainloader,9,1001,10,'C:/Users/com/Desktop/pytorch/GAN/ex1/')

# plot
plt.figure(figsize=(20,10))
plt.plot(g_losses)
plt.plot(d_losses)
plt.legend(['generator','discriminator'])
plt.title('Loss')
plt.savefig('C:/Users/com/Desktop/pytorch/GAN/image/128/dcgan/acoustic/SOD_40/GAN_loss.png')

## =======================
# spec_original 이미지 저장
# Spec_Data = load.Folder_data_Read('D:/spec_1sec/128/spec_acoustic/SB_40',2000)
#
# for i in range(len(Spec_Data)):
#     plt.imsave('C:/Users/com/Desktop/pytorch/GAN/image/original_image/128/spec_acou/SB_40/spectrogram_{:04d}.png'.format(i+1), Spec_Data[i])



