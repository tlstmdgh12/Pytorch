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
import copy
import time
import MoCo.MoCo_mnist.comparison_group.DeepSMOE_based.Main_DeepSMOTE as main
import model.structure.CNN as Cnn
torch.cuda.empty_cache() #gpu 캐시 데이터 삭제 - gpu out-of-memory 해결
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
warnings.filterwarnings(action='ignore') #userwarning 감추기

def Generate_imbal_2(raw_datasets,classes,mj_class,imbal_ratio):
    all_x = []
    all_x_q = []
    all_x_k = []

    #loader에서 데이터 빼오는 부분
    for batch_idx, (data, target) in enumerate(raw_datasets):

        x = data[0]
        x_q = data[1]
        x_k = data[2]

        all_x.append(x)
        all_x_q.append(x_q)
        all_x_k.append(x_k)

    all_x = torch.cat(all_x,0)
    all_x_q = torch.cat(all_x_q,0)
    all_x_k = torch.cat(all_x_k,0)

    labels = raw_datasets.targets[:]

    #빼온 데이터로 imbalance 상황 만드는 부분
    sum_mi_x = []
    sum_mi_x_q = []
    sum_mi_x_k = []
    sum_mi_labels = []

    for i in classes:
        # mj_sample_size = int(mj_num)

        if i == mj_class :
            mj_sample_size = len(all_x[labels == i])

            mj_x = all_x[labels == i][:mj_sample_size]
            mj_x_q = all_x_q[labels== i][:mj_sample_size]
            mj_x_k = all_x_k[labels== i][:mj_sample_size]
            mj_labels = labels[labels== i][:mj_sample_size]

        else :

            len_data = len(labels[labels == i])
            mi_sample_size = int(len_data * imbal_ratio)

            np.random.seed(42)
            shuffle = np.random.choice(len_data,mi_sample_size, replace=False)

            mi_x = all_x[labels== i][shuffle]
            mi_x_q = all_x_q[labels== i][shuffle]
            mi_x_k = all_x_k[labels== i][shuffle]
            mi_labels = labels[labels== i][shuffle]

            sum_mi_x.append(mi_x)
            sum_mi_x_q.append(mi_x_q)
            sum_mi_x_k.append(mi_x_k)
            sum_mi_labels.append(mi_labels)

    #moco tr 용으로 x_q, x_k / oversampling 용으로 x, labels 사용
    sum_mi_x = torch.cat(sum_mi_x, dim=0)
    sum_mi_x_q = torch.cat(sum_mi_x_q, dim=0)
    sum_mi_x_k = torch.cat(sum_mi_x_k, dim=0)
    sum_mi_labels = torch.cat(sum_mi_labels, dim=0)

    # lincls tr용으로 imbal_x,imbal_label 사용
    imbal_x = torch.cat([mj_x, sum_mi_x], dim=0)
    imbal_x_q = torch.cat([mj_x_q, sum_mi_x_q], dim=0)
    imbal_x_k = torch.cat([mj_x_q, sum_mi_x_k], dim=0)
    imbal_label = torch.cat([mj_labels, sum_mi_labels], dim=0)

    print('Sampling Done')

    return imbal_x, imbal_x_q, imbal_x_k, imbal_label


# Queue 생성 ============================================================================================================

input = torch.randn(2,3)
mat2 = torch.randn((3,3))

print(f'mat1:{input}')
print(f'mat2:{mat2}')
print(torch.mm(input,mat2))


















