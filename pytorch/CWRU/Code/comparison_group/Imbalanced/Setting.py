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
        self.normal_path = 'D:\\Data\\CWRU\\not_normalize\\1024\\Overlap_N'
        self.de_path = 'D:\\Data\\CWRU\\not_normalize\\1024\\12k_FE_6'
        self.x = ['B7_x', 'I7_x', 'O7_x', 'B21_x', 'I21_x', 'O21_x']  # 이상 데이터만
        self.y = ['B7_y', 'I7_y', 'O7_y', 'B21_y', 'I21_y', 'O21_y']  # 이상 데이터만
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
            Tr_x, Tr_y, Te_x, Te_y = main.Imbal_sampling(self.normal_path, self.de_path, self.x, self.y, self.imbal_ratio, self.split_ratio)

            '# Classification'
            Cls_tr_set = main.Custom_data(Tr_x, Tr_y)
            Cls_tr_loader = DataLoader(Cls_tr_set, batch_size=64, shuffle=True)

            Cls_te_set = main.Custom_data(Te_x, Te_y)
            Cls_te_loader = DataLoader(Cls_te_set, batch_size=32, shuffle=True)

            Clssifier = main.Lincls_7().to(device)
            confusion, precision, recall, f1 = Cnn.train_eval(Cls_tr_loader, Cls_te_loader, Clssifier, self.lincls_lr,
                                                              self.lincls_ep)

            perform = [precision, recall, f1]
            Perform_Result.append(perform)
            Confusion_Result.append(confusion)
            total_end_time = time.time() - exper_start_time
            print('1회 실험 소요된 시간 ... : {:.2f}'.format(total_end_time))

        pre_recall_f1_path = os.path.join(
            'C:\\Users\\com\\Desktop\\pytorch\\save_performance\\CWRU\\Imbalance\\12k_FE\\1024\\pre_recall_f1', self.csv_name)
        confusion_path = os.path.join(
            'C:\\Users\\com\\Desktop\\pytorch\\save_performance\\CWRU\\Imbalance\\12k_FE\\1024\\confusion', self.csv_name)

        Perform_Result = np.array(Perform_Result)
        df_1 = pd.DataFrame(Perform_Result)
        df_1.to_csv(pre_recall_f1_path, index=False, header=False)

        # confusion matrix 저장
        Confusion_Result = np.array(Confusion_Result)
        Confusion_Result = Confusion_Result.reshape((-1, 7))
        df_2 = pd.DataFrame(Confusion_Result)
        df_2.to_csv(confusion_path, index=False, header=False)

#signal 1024 - class 14
class Imbalanced_14:
    def __init__(self,exper_num_,imbal_ratio,
                 lincls_ep, lincls_lr, csv_name):

        self.exper_num_ = exper_num_
        self.normal_path = 'D:\\Data\\CWRU\\not_normalize\\1024\\N'
        self.de_path = 'D:\\Data\\CWRU\\not_normalize\\1024\\12k_FE_14'
        self.x = ['B21_x','B14_x','B7_x','I21_x','I14_x','I7_x','O21_3_x','O21_6_x',
                  'O14_3_x','O14_6_x','O7_3_x','O7_6_x','O7_12_x']
        self.y = ['B21_y','B14_y','B7_y','I21_y','I14_y','I7_y','O21_3_y','O21_6_y',
                  'O14_3_y','O14_6_y','O7_3_y','O7_6_y','O7_12_y']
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
            Tr_x, Tr_y, Te_x, Te_y = main.Imbal_sampling_2(self.normal_path, self.de_path, self.x, self.y, self.imbal_ratio, self.split_ratio)

            '# Classification'
            Cls_tr_set = main.Custom_data(Tr_x, Tr_y)
            Cls_tr_loader = DataLoader(Cls_tr_set, batch_size=64, shuffle=True)

            Cls_te_set = main.Custom_data(Te_x, Te_y)
            Cls_te_loader = DataLoader(Cls_te_set, batch_size=32, shuffle=True)

            Clssifier = main.Lincls_14().to(device)
            confusion, precision, recall, f1 = Cnn.train_eval(Cls_tr_loader, Cls_te_loader, Clssifier, self.lincls_lr,
                                                              self.lincls_ep)

            perform = [precision, recall, f1]
            Perform_Result.append(perform)
            Confusion_Result.append(confusion)
            total_end_time = time.time() - exper_start_time
            print('1회 실험 소요된 시간 ... : {:.2f}'.format(total_end_time))

        pre_recall_f1_path = os.path.join(
            'C:\\Users\\com\\Desktop\\pytorch\\save_performance\\CWRU\\Imbalance\\12k_FE\\1024\\pre_recall_f1', self.csv_name)
        confusion_path = os.path.join(
            'C:\\Users\\com\\Desktop\\pytorch\\save_performance\\CWRU\\Imbalance\\12k_FE\\1024\\confusion', self.csv_name)

        Perform_Result = np.array(Perform_Result)
        df_1 = pd.DataFrame(Perform_Result)
        df_1.to_csv(pre_recall_f1_path, index=False, header=False)

        # confusion matrix 저장
        Confusion_Result = np.array(Confusion_Result)
        Confusion_Result = Confusion_Result.reshape((-1, 16))
        df_2 = pd.DataFrame(Confusion_Result)
        df_2.to_csv(confusion_path, index=False, header=False)

#signal 1024 - class 16
class Imbalanced_16:
    def __init__(self,exper_num_,imbal_ratio,
                 lincls_ep, lincls_lr, csv_name):

        self.exper_num_ = exper_num_
        self.normal_path = 'D:\\Data\\CWRU\\normalize\\1024\\Overlap_N'
        self.de_path = 'D:\\Data\\CWRU\\normalize\\1024\\12k_DE_16'
        self.x = ['B28_x','B21_x','B14_x','B7_x','I28_x','I21_x','I14_x','I7_x','O21_3_x','O21_6_x',
                     'O21_12_x','O14_6_x','O7_3_x','O7_6_x','O7_12_x']
        self.y = ['B28_y','B21_y','B14_y','B7_y','I28_y','I21_y','I14_y','I7_y','O21_3_y','O21_6_y',
                    'O21_12_y','O14_6_y','O7_3_y','O7_6_y','O7_12_y']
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
            Tr_x, Tr_y, Te_x, Te_y = main.Imbal_sampling(self.normal_path, self.de_path, self.x, self.y, self.imbal_ratio, self.split_ratio)

            '# Classification'
            Cls_tr_set = main.Custom_data(Tr_x, Tr_y)
            Cls_tr_loader = DataLoader(Cls_tr_set, batch_size=64, shuffle=True)

            Cls_te_set = main.Custom_data(Te_x, Te_y)
            Cls_te_loader = DataLoader(Cls_te_set, batch_size=32, shuffle=True)

            Clssifier = main.Lincls_16().to(device)
            confusion, precision, recall, f1 = Cnn.train_eval(Cls_tr_loader, Cls_te_loader, Clssifier, self.lincls_lr,
                                                              self.lincls_ep)

            perform = [precision, recall, f1]
            Perform_Result.append(perform)
            Confusion_Result.append(confusion)
            total_end_time = time.time() - exper_start_time
            print('1회 실험 소요된 시간 ... : {:.2f}'.format(total_end_time))

        pre_recall_f1_path = os.path.join(
            'C:\\Users\\com\\Desktop\\pytorch\\save_performance\\CWRU\\Imbalance\\12k_DE\\1024\\pre_recall_f1', self.csv_name)
        confusion_path = os.path.join(
            'C:\\Users\\com\\Desktop\\pytorch\\save_performance\\CWRU\\Imbalance\\12k_DE\\1024\\confusion', self.csv_name)

        Perform_Result = np.array(Perform_Result)
        df_1 = pd.DataFrame(Perform_Result)
        df_1.to_csv(pre_recall_f1_path, index=False, header=False)

        # confusion matrix 저장
        Confusion_Result = np.array(Confusion_Result)
        Confusion_Result = Confusion_Result.reshape((-1, 16))
        df_2 = pd.DataFrame(Confusion_Result)
        df_2.to_csv(confusion_path, index=False, header=False)

#signal 5120 - class 6
class Medium_Imbalanced_7:
    def __init__(self,exper_num_,imbal_ratio,
                 lincls_ep, lincls_lr, csv_name):

        self.exper_num_ = exper_num_
        self.normal_path = 'D:\\Data\\CWRU\\not_normalize\\5120\\Overlap_N_75'
        self.de_path = 'D:\\Data\\CWRU\\not_normalize\\5120\\12k_FE_6'
        self.x = ['B7_x', 'I7_x', 'O7_x', 'B21_x', 'I21_x', 'O21_x']
        self.y = ['B7_y', 'I7_y', 'O7_y', 'B21_y', 'I21_y', 'O21_y']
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
            Tr_x, Tr_y, Te_x, Te_y = main.Imbal_sampling(self.normal_path, self.de_path, self.x, self.y, self.imbal_ratio, self.split_ratio)

            '# Classification'
            Cls_tr_set = main.Custom_data_3(Tr_x, Tr_y)
            Cls_tr_loader = DataLoader(Cls_tr_set, batch_size=32, shuffle=True)

            Cls_te_set = main.Custom_data_3(Te_x, Te_y)
            Cls_te_loader = DataLoader(Cls_te_set, batch_size=32, shuffle=True)

            Clssifier = main.Medium_Lincls_7().to(device)
            confusion, precision, recall, f1 = Cnn.train_eval(Cls_tr_loader, Cls_te_loader, Clssifier, self.lincls_lr,
                                                              self.lincls_ep)

            perform = [precision, recall, f1]
            Perform_Result.append(perform)
            Confusion_Result.append(confusion)
            total_end_time = time.time() - exper_start_time
            print('1회 실험 소요된 시간 ... : {:.2f}'.format(total_end_time))

        pre_recall_f1_path = os.path.join(
            'C:\\Users\\com\\Desktop\\pytorch\\save_performance\\CWRU\\Imbalance\\12k_FE\\5120\\pre_recall_f1', self.csv_name)
        confusion_path = os.path.join(
            'C:\\Users\\com\\Desktop\\pytorch\\save_performance\\CWRU\\Imbalance\\12k_FE\\5120\\confusion', self.csv_name)

        Perform_Result = np.array(Perform_Result)
        df_1 = pd.DataFrame(Perform_Result)
        df_1.to_csv(pre_recall_f1_path, index=False, header=False)

        # confusion matrix 저장
        Confusion_Result = np.array(Confusion_Result)
        Confusion_Result = Confusion_Result.reshape((-1, 7))
        df_2 = pd.DataFrame(Confusion_Result)
        df_2.to_csv(confusion_path, index=False, header=False)

#signal 10240 - class 7
class Long_Imbalanced_7:
    def __init__(self,exper_num_,imbal_ratio,
                 lincls_ep, lincls_lr, csv_name):

        self.exper_num_ = exper_num_
        self.normal_path = 'D:\\Data\\CWRU\\normalize\\10240\\Overlap_N_50'
        self.de_path = 'D:\\Data\\CWRU\\normalize\\10240\\12k_FE_6'
        self.x = ['B7_x', 'I7_x', 'O7_x', 'B21_x', 'I21_x', 'O21_x']
        self.y = ['B7_y', 'I7_y', 'O7_y', 'B21_y', 'I21_y', 'O21_y']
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
            Tr_x, Tr_y, Te_x, Te_y = main.Imbal_sampling(self.normal_path, self.de_path, self.x, self.y, self.imbal_ratio, self.split_ratio)

            '# Classification'
            Cls_tr_set = main.Custom_data_2(Tr_x, Tr_y)
            Cls_tr_loader = DataLoader(Cls_tr_set, batch_size=32, shuffle=True)

            Cls_te_set = main.Custom_data_2(Te_x, Te_y)
            Cls_te_loader = DataLoader(Cls_te_set, batch_size=32, shuffle=True)

            Clssifier = main.Long_Lincls_7().to(device)
            confusion, precision, recall, f1 = Cnn.train_eval(Cls_tr_loader, Cls_te_loader, Clssifier, self.lincls_lr,
                                                              self.lincls_ep)

            perform = [precision, recall, f1]
            Perform_Result.append(perform)
            Confusion_Result.append(confusion)
            total_end_time = time.time() - exper_start_time
            print('1회 실험 소요된 시간 ... : {:.2f}'.format(total_end_time))

        pre_recall_f1_path = os.path.join(
            'C:\\Users\\com\\Desktop\\pytorch\\save_performance\\CWRU\\Imbalance\\12k_FE\\10240\\pre_recall_f1', self.csv_name)
        confusion_path = os.path.join(
            'C:\\Users\\com\\Desktop\\pytorch\\save_performance\\CWRU\\Imbalance\\12k_FE\\10240\\confusion', self.csv_name)

        Perform_Result = np.array(Perform_Result)
        df_1 = pd.DataFrame(Perform_Result)
        df_1.to_csv(pre_recall_f1_path, index=False, header=False)

        # confusion matrix 저장
        Confusion_Result = np.array(Confusion_Result)
        Confusion_Result = Confusion_Result.reshape((-1, 7))
        df_2 = pd.DataFrame(Confusion_Result)
        df_2.to_csv(confusion_path, index=False, header=False)

#signal 10240 - class 6
class Long_Imbalanced_6:
    def __init__(self,exper_num_,imbal_ratio,
                 lincls_ep, lincls_lr, csv_name):

        self.exper_num_ = exper_num_
        self.normal_path = 'D:\\Data\\CWRU\\normalize\\10240\\Overlap_N'
        self.de_path = 'D:\\Data\\CWRU\\normalize\\10240\\12k_DE_6'
        self.x = ['B_x', 'I_x', 'O3_x', 'O6_x', 'O12_x']
        self.y = ['B_y', 'I_y', 'O3_y', 'O6_y', 'O12_y']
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
            Tr_x, Tr_y, Te_x, Te_y = main.Imbal_sampling_2(self.normal_path, self.de_path, self.x, self.y, self.imbal_ratio, self.split_ratio)

            '# Classification'
            Cls_tr_set = main.Custom_data_2(Tr_x, Tr_y)
            Cls_tr_loader = DataLoader(Cls_tr_set, batch_size=32, shuffle=True)

            Cls_te_set = main.Custom_data_2(Te_x, Te_y)
            Cls_te_loader = DataLoader(Cls_te_set, batch_size=32, shuffle=True)

            Clssifier = main.Long_Lincls().to(device)
            confusion, precision, recall, f1 = Cnn.train_eval(Cls_tr_loader, Cls_te_loader, Clssifier, self.lincls_lr,
                                                              self.lincls_ep)

            perform = [precision, recall, f1]
            Perform_Result.append(perform)
            Confusion_Result.append(confusion)
            total_end_time = time.time() - exper_start_time
            print('1회 실험 소요된 시간 ... : {:.2f}'.format(total_end_time))

        pre_recall_f1_path = os.path.join(
            'C:\\Users\\com\\Desktop\\pytorch\\save_performance\\CWRU\\Imbalance\\12k_DE\\10240\\pre_recall_f1', self.csv_name)
        confusion_path = os.path.join(
            'C:\\Users\\com\\Desktop\\pytorch\\save_performance\\CWRU\\Imbalance\\12k_DE\\10240\\confusion', self.csv_name)

        Perform_Result = np.array(Perform_Result)
        df_1 = pd.DataFrame(Perform_Result)
        df_1.to_csv(pre_recall_f1_path, index=False, header=False)

        # confusion matrix 저장
        Confusion_Result = np.array(Confusion_Result)
        Confusion_Result = Confusion_Result.reshape((-1, 6))
        df_2 = pd.DataFrame(Confusion_Result)
        df_2.to_csv(confusion_path, index=False, header=False)

#signal 10240 - class 16
class Long_Imbalanced_16:
    def __init__(self,exper_num_,imbal_ratio,
                 lincls_ep, lincls_lr, csv_name):

        self.exper_num_ = exper_num_
        self.normal_path = 'D:\\Data\\CWRU\\normalize\\10240\\Overlap_N'
        self.de_path = 'D:\\Data\\CWRU\\normalize\\10240\\12k_DE_16'
        self.x = ['B28_x','B21_x','B14_x','B7_x','I28_x','I21_x','I14_x','I7_x','O21_3_x','O21_6_x',
                     'O21_12_x','O14_6_x','O7_3_x','O7_6_x','O7_12_x']
        self.y = ['B28_y','B21_y','B14_y','B7_y','I28_y','I21_y','I14_y','I7_y','O21_3_y','O21_6_y',
                    'O21_12_y','O14_6_y','O7_3_y','O7_6_y','O7_12_y']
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
            Tr_x, Tr_y, Te_x, Te_y = main.Imbal_sampling_2(self.normal_path, self.de_path, self.x, self.y, self.imbal_ratio, self.split_ratio)

            '# Classification'
            Cls_tr_set = main.Custom_data_2(Tr_x, Tr_y)
            Cls_tr_loader = DataLoader(Cls_tr_set, batch_size=32, shuffle=True)

            Cls_te_set = main.Custom_data_2(Te_x, Te_y)
            Cls_te_loader = DataLoader(Cls_te_set, batch_size=32, shuffle=True)

            Clssifier = main.Long_Lincls_2().to(device)
            confusion, precision, recall, f1 = Cnn.train_eval(Cls_tr_loader, Cls_te_loader, Clssifier, self.lincls_lr,
                                                              self.lincls_ep)

            perform = [precision, recall, f1]
            Perform_Result.append(perform)
            Confusion_Result.append(confusion)
            total_end_time = time.time() - exper_start_time
            print('1회 실험 소요된 시간 ... : {:.2f}'.format(total_end_time))

        pre_recall_f1_path = os.path.join(
            'C:\\Users\\com\\Desktop\\pytorch\\save_performance\\CWRU\\Imbalance\\12k_DE\\10240\\pre_recall_f1', self.csv_name)
        confusion_path = os.path.join(
            'C:\\Users\\com\\Desktop\\pytorch\\save_performance\\CWRU\\Imbalance\\12k_DE\\10240\\confusion', self.csv_name)

        Perform_Result = np.array(Perform_Result)
        df_1 = pd.DataFrame(Perform_Result)
        df_1.to_csv(pre_recall_f1_path, index=False, header=False)

        # confusion matrix 저장
        Confusion_Result = np.array(Confusion_Result)
        Confusion_Result = Confusion_Result.reshape((-1, 16))
        df_2 = pd.DataFrame(Confusion_Result)
        df_2.to_csv(confusion_path, index=False, header=False)

#signal 10240 - class 14(12k_FE)
class Long_Imbalanced_14:
    def __init__(self,exper_num_,imbal_ratio,
                 lincls_ep, lincls_lr, csv_name):

        self.exper_num_ = exper_num_
        self.normal_path = 'D:\\Data\\CWRU\\not_normalize\\10240\\N'
        self.de_path = 'D:\\Data\\CWRU\\not_normalize\\10240\\12k_FE_14'
        self.x = ['B21_x','B14_x','B7_x','I21_x','I14_x','I7_x','O21_3_x','O21_6_x',
                  'O14_3_x','O14_6_x','O7_3_x','O7_6_x','O7_12_x']
        self.y = ['B21_y','B14_y','B7_y','I21_y','I14_y','I7_y','O21_3_y','O21_6_y',
                  'O14_3_y','O14_6_y','O7_3_y','O7_6_y','O7_12_y']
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
            Tr_x, Tr_y, Te_x, Te_y = main.Imbal_sampling_2(self.normal_path, self.de_path, self.x, self.y, self.imbal_ratio, self.split_ratio)

            '# Classification'
            Cls_tr_set = main.Custom_data_2(Tr_x, Tr_y)
            Cls_tr_loader = DataLoader(Cls_tr_set, batch_size=32, shuffle=True)

            Cls_te_set = main.Custom_data_2(Te_x, Te_y)
            Cls_te_loader = DataLoader(Cls_te_set, batch_size=32, shuffle=True)

            Clssifier = main.Long_Lincls_14().to(device)
            confusion, precision, recall, f1 = Cnn.train_eval(Cls_tr_loader, Cls_te_loader, Clssifier, self.lincls_lr,
                                                              self.lincls_ep)

            perform = [precision, recall, f1]
            Perform_Result.append(perform)
            Confusion_Result.append(confusion)
            total_end_time = time.time() - exper_start_time
            print('1회 실험 소요된 시간 ... : {:.2f}'.format(total_end_time))

        pre_recall_f1_path = os.path.join(
            'C:\\Users\\com\\Desktop\\pytorch\\save_performance\\CWRU\\Imbalance\\12k_FE\\10240\\pre_recall_f1', self.csv_name)
        confusion_path = os.path.join(
            'C:\\Users\\com\\Desktop\\pytorch\\save_performance\\CWRU\\Imbalance\\12k_FE\\10240\\confusion', self.csv_name)

        Perform_Result = np.array(Perform_Result)
        df_1 = pd.DataFrame(Perform_Result)
        df_1.to_csv(pre_recall_f1_path, index=False, header=False)

        # confusion matrix 저장
        Confusion_Result = np.array(Confusion_Result)
        Confusion_Result = Confusion_Result.reshape((-1, 14))
        df_2 = pd.DataFrame(Confusion_Result)
        df_2.to_csv(confusion_path, index=False, header=False)


