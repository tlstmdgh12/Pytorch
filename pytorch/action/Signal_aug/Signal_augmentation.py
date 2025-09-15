import model.structure.CNN as Cnn
import model.structure.DeepSMOTE as Deep
import action.Classification.signal.experiment_setting.DeepSMOTE_setting as exper
import load.Data_load as load
import pandas as pd
import collections
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset
import numpy as np
from sklearn.neighbors import NearestNeighbors
from torchsummary import summary
import time
import os
import warnings
import gc
warnings.filterwarnings(action='ignore')
from tsaug.visualization import plot  #runtimewarning 뜸
from tsaug import TimeWarp, Crop, Quantize, Drift, Reverse, AddNoise, Dropout


## augmentation 방법들 설명 ==============================================================================================='

# plot(signal, idx) -> idx = 빨간색으로 체크됨, 그것 말고 기능은 없음(빨간 부분만 signal에 변형을 주는 것이 아님 말그대로 표시만 됨)

# my_aug = (TimeWarp() * 5     # random으로 5개 signal을 확장 또는 축소
#            + Crop(size=300)  # random crop subsequences with length 300'
#            + Quantize(n_levels=[10, 20, 30])  # random quantize to 10-, 20-, or 30- level sets'
#            + Drift(max_drift=(0.1, 0.5)) @ 0.8  # with 80% probability, random drift the signal up to 10% - 50%'
#            + Reverse() @ 0.5 # with 50% probability, reverse the sequence              '
#            + AddNoise(scale=(0.01, 0.05)) @ 0.5  # with 50% probability, add random noise up to 1% - 5%
#            + Dropout(p=0.1,fill=0,size=[int(0.001 * samplerate), int(0.01 * samplerate), int(0.1 * samplerate)])  # drop out 10% of the time points (dropped out units are 1 ms, 10 ms, or 100 ms) and fill the dropped out points with zeros

##======================================================================================================================
signal = np.arange(20)


Major_x,Major_y=load.ONE_sample_Read('D:/Data/signal_data/array/normalization/10240')
Major_x = Major_x[1000:1005,2000:3000]

S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y=load.ONE_mi_sample_Read('D:/Data/signal_data/csv/normalization/10240',1,10,10,10240,42) #97,3

Minor_x = S_Minor_x[10:15,2000:3000]

idx = np.zeros(shape=(5,1000))
idx[:,:int(1000*0.5)] = 1

plot(Major_x)
plot(Minor_x)


my_augmenter = (#TimeWarp() * 1
                  # + Crop(size=2) @ 0.6
                  # + AddNoise(scale=(0.01, 0.05)) @ 0.5
                  Drift(max_drift=(0.8, 0.9)) @ 1.0
                  # + Reverse() @ 0.5)
    )


signal_aug, idx_aug = my_augmenter.augment(Major_x, idx)
plot(signal_aug, idx_aug)


signal_aug, idx_aug = my_augmenter.augment(Minor_x, idx)
plot(signal_aug)









