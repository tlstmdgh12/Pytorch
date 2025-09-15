import torch
import warnings
import time
import CWRU.Code.comparison_group.Imbalanced.Setting as set
warnings.filterwarnings(action='ignore') #userwarning 감추기
torch.cuda.empty_cache() #gpu 캐시 데이터 삭제 - gpu out-of-memory 해결
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

total_start_time = time.time()

act = set.Imbalanced_7(exper_num_=20, imbal_ratio=1/60,
                         lincls_ep=20, lincls_lr=0.0002, csv_name='Imbal_7_S_not_normal.csv')
act.Run(exper_name='Imbal_7_S_not_normal', fig_name='Imbal_7_S_not_normal.png')


act = set.Imbalanced_7(exper_num_=10, imbal_ratio=1/40,
                         lincls_ep=20, lincls_lr=0.001, csv_name='Imbal_7_M_not_normal.csv')
act.Run(exper_name='Imbal_7_M_not_normal', fig_name='Imbal_7_M_not_normal.png')


act = set.Imbalanced_7(exper_num_=10, imbal_ratio=1/20,
                         lincls_ep=40, lincls_lr=0.0002, csv_name='Imbal_7_W_not_normal.csv')
act.Run(exper_name='Imbal_7_W_not_normal', fig_name='Imbal_7_W_not_normal.png')




# =====================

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
import CWRU.Code.comparison_group.DeepSMOTE_based.Main as main
import model.structure.CNN as Cnn
torch.cuda.empty_cache() #gpu 캐시 데이터 삭제 - gpu out-of-memory 해결
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
warnings.filterwarnings(action='ignore') #userwarning 감추기


#signal 1024 - class 7
class Imbalanced_7:
    def __init__(self,exper_num_,imbal_ratio,
                 lincls_ep, lincls_lr, csv_name):

        self.exper_num_ = exper_num_
        normal_path = 'D:\\Data\\CWRU\\not_normalize\\1024\\Overlap_N'
        de_path = 'D:\\Data\\CWRU\\not_normalize\\1024\\12k_FE_6'
        x = ['B7_x', 'I7_x', 'O7_x', 'B21_x', 'I21_x', 'O21_x']  # 이상 데이터만
        y = ['B7_y', 'I7_y', 'O7_y', 'B21_y', 'I21_y', 'O21_y']  # 이상 데이터만
        self.imbal_ratio = imbal_ratio
        self.split_ratio = 8
        self.lincls_ep = lincls_ep
        self.lincls_lr = lincls_lr
        self.csv_name = csv_name

    def Run(self, exper_name, fig_name):
        Perform_Result = []
        Confusion_Result = []

        for exper_num in range(self.exper_num_):
            self.fig = f'{fig_name}_{exper_num + 1}.png'  # figure name

            print(f'{exper_num + 1}번째 {exper_name} 실험 진행중입니다 ==============================================================')

            exper_start_time = time.time()

            '# Data Sampling(for class imbalance)'
            Tr_x, Tr_y, Te_x, Te_y = main.Imbal_sampling(normal_path, de_path, x, y, 1/10,8)
