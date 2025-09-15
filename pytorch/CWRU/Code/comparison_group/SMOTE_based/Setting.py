import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset,DataLoader,random_split
import load.Data_load as load
import pandas as pd
import numpy as np
import time
from sklearn.neighbors import NearestNeighbors
from matplotlib import pyplot as plt
from sklearn.metrics import accuracy_score, f1_score,precision_score, recall_score, confusion_matrix
import CWRU.Code.comparison_group.SMOTE_based.Main as main
import model.structure.CNN as Cnn

torch.cuda.empty_cache() #gpu 캐시 데이터 삭제 - gpu out-of-memory 해결
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
# warnings.filterwarnings(action='ignore') #userwarning 감추기

#signal len 1024
class Standard_SMOTE_6:
    def __init__(self, exper_num_, imbal_ratio,
                 lincls_ep, lincls_lr, csv_name):

        self.exper_num_ = exper_num_
        self.classes = [0, 1, 2, 3, 4, 5]
        self.imbal_ratio = imbal_ratio
        self.split_ratio = 8
        self.normal_path = 'D:\\Data\\CWRU\\normalize\\Overlap_N'
        self.de_path = 'D:\\Data\\CWRU\\normalize\\12k_DE_new'
        self.x = ['B_x', 'I_x', 'O3_x', 'O6_x', 'O12_x']
        self.y = ['B_y', 'I_y', 'O3_y', 'O6_y', 'O12_y']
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
            Tr_x, Tr_y, Te_x, Te_y = main.Imbal_sampling(self.normal_path, self.de_path, self.x, self.y,
                                                           self.imbal_ratio, self.split_ratio)

            '# Data generate by smote'
            G_x, G_y = main.Generate_data(Tr_x,Tr_y,5000,self.classes)

            '# Augmentation'
            Sum_Tr_x = np.concatenate((Tr_x, G_x))
            Sum_Tr_y = np.concatenate((Tr_y, G_y))

            '# Classification'
            Cls_tr_set = main.Custom_data(Sum_Tr_x, Sum_Tr_y)
            Cls_tr_loader = DataLoader(Cls_tr_set, batch_size=64, shuffle=True)

            Cls_te_set = main.Custom_data(Te_x, Te_y)
            Cls_te_loader = DataLoader(Cls_te_set, batch_size=32, shuffle=True)

            Clssifier = main.Lincls_6().to(device)
            confusion, precision, recall, f1 = Cnn.train_eval(Cls_tr_loader, Cls_te_loader, Clssifier, self.lincls_lr,
                                                              self.lincls_ep)

            perform = [precision, recall, f1]
            Perform_Result.append(perform)
            Confusion_Result.append(confusion)
            total_end_time = time.time() - exper_start_time
            print('1회 실험 소요된 시간 ... : {:.2f}'.format(total_end_time))

        pre_recall_f1_path = os.path.join(
            'C:\\Users\\com\\Desktop\\pytorch\\save_performance\\CWRU\\SMOTE\\1024\\12k_DE\\pre_recall_f1', self.csv_name)
        confusion_path = os.path.join(
            'C:\\Users\\com\\Desktop\\pytorch\\save_performance\\CWRU\\SMOTE\\1024\\12k_DE\\confusion', self.csv_name)

        Perform_Result = np.array(Perform_Result)
        df_1 = pd.DataFrame(Perform_Result)
        df_1.to_csv(pre_recall_f1_path, index=False, header=False)

        # confusion matrix 저장
        Confusion_Result = np.array(Confusion_Result)
        Confusion_Result = Confusion_Result.reshape((-1, 6))
        df_2 = pd.DataFrame(Confusion_Result)
        df_2.to_csv(confusion_path, index=False, header=False)

class Standard_SMOTE_7:
    def __init__(self, exper_num_, imbal_ratio,
                 lincls_ep, lincls_lr, csv_name):

        self.exper_num_ = exper_num_
        self.classes = [0, 1, 2, 3, 4, 5, 6]
        self.imbal_ratio = imbal_ratio
        self.split_ratio = 8
        self.normal_path = 'D:\\Data\\CWRU\\not_normalize\\5120\\Overlap_N_75'
        self.de_path = 'D:\\Data\\CWRU\\not_normalize\\5120\\12k_FE_6'
        self.x = ['B7_x', 'I7_x', 'O7_x', 'B21_x', 'I21_x', 'O21_x']
        self.y = ['B7_y', 'I7_y', 'O7_y', 'B21_y', 'I21_y', 'O21_y']
        self.imbal_ratio = imbal_ratio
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
            Tr_x, Tr_y, Te_x, Te_y = main.Imbal_sampling(self.normal_path, self.de_path, self.x, self.y,
                                                           self.imbal_ratio, self.split_ratio)

            '# Data generate by smote'
            G_x, G_y = main.Generate_data(Tr_x,Tr_y,1000,self.classes)

            '# Augmentation'
            Sum_Tr_x = np.concatenate((Tr_x, G_x))
            Sum_Tr_y = np.concatenate((Tr_y, G_y))

            '# Classification'
            Cls_tr_set = main.Custom_data(Sum_Tr_x, Sum_Tr_y,1024)
            Cls_tr_loader = DataLoader(Cls_tr_set, batch_size=64, shuffle=True)

            Cls_te_set = main.Custom_data(Te_x, Te_y,1024)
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
            'C:\\Users\\com\\Desktop\\pytorch\\save_performance\\CWRU\\SMOTE\\1024\\12k_FE\\pre_recall_f1', self.csv_name)
        confusion_path = os.path.join(
            'C:\\Users\\com\\Desktop\\pytorch\\save_performance\\CWRU\\SMOTE\\1024\\12k_FE\\confusion', self.csv_name)

        Perform_Result = np.array(Perform_Result)
        df_1 = pd.DataFrame(Perform_Result)
        df_1.to_csv(pre_recall_f1_path, index=False, header=False)

        # confusion matrix 저장
        Confusion_Result = np.array(Confusion_Result)
        Confusion_Result = Confusion_Result.reshape((-1, 7))
        df_2 = pd.DataFrame(Confusion_Result)
        df_2.to_csv(confusion_path, index=False, header=False)

class Standard_SMOTE_14:
    def __init__(self, exper_num_, imbal_ratio,
                 lincls_ep, lincls_lr, csv_name):

        self.exper_num_ = exper_num_
        self.classes = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]
        self.imbal_ratio = imbal_ratio
        self.split_ratio = 8
        self.normal_path = 'D:\\Data\\CWRU\\not_normalize\\1024\\N'
        self.de_path = 'D:\\Data\\CWRU\\not_normalize\\1024\\12k_FE_14'
        self.x = ['B21_x','B14_x','B7_x','I21_x','I14_x','I7_x','O21_3_x','O21_6_x',
                  'O14_3_x','O14_6_x','O7_3_x','O7_6_x','O7_12_x']
        self.y = ['B21_y','B14_y','B7_y','I21_y','I14_y','I7_y','O21_3_y','O21_6_y',
                  'O14_3_y','O14_6_y','O7_3_y','O7_6_y','O7_12_y']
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
            Tr_x, Tr_y, Te_x, Te_y = main.Imbal_sampling_2(self.normal_path, self.de_path, self.x, self.y,
                                                           self.imbal_ratio, self.split_ratio)

            '# Data generate by smote'
            G_x, G_y = main.Generate_data(Tr_x,Tr_y,5000,self.classes)

            '# Augmentation'
            Sum_Tr_x = np.concatenate((Tr_x, G_x))
            Sum_Tr_y = np.concatenate((Tr_y, G_y))

            '# Classification'
            Cls_tr_set = main.Custom_data(Sum_Tr_x, Sum_Tr_y)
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
            'C:\\Users\\com\\Desktop\\pytorch\\save_performance\\CWRU\\SMOTE\\1024\\12k_FE\\pre_recall_f1', self.csv_name)
        confusion_path = os.path.join(
            'C:\\Users\\com\\Desktop\\pytorch\\save_performance\\CWRU\\SMOTE\\1024\\12k_FE\\confusion', self.csv_name)

        Perform_Result = np.array(Perform_Result)
        df_1 = pd.DataFrame(Perform_Result)
        df_1.to_csv(pre_recall_f1_path, index=False, header=False)

        # confusion matrix 저장
        Confusion_Result = np.array(Confusion_Result)
        Confusion_Result = Confusion_Result.reshape((-1, 14))
        df_2 = pd.DataFrame(Confusion_Result)
        df_2.to_csv(confusion_path, index=False, header=False)

class Standard_SMOTE_16:
    def __init__(self, exper_num_, imbal_ratio,
                 lincls_ep, lincls_lr, csv_name):

        self.exper_num_ = exper_num_
        self.classes = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
        self.imbal_ratio = imbal_ratio
        self.split_ratio = 8
        self.normal_path = 'D:\\Data\\CWRU\\normalize\\Normal'
        self.de_path = 'D:\\Data\\CWRU\\normalize\\12k_DE'
        self.x = ['B28_x', 'B21_x', 'B14_x', 'B7_x', 'I28_x', 'I21_x', 'I14_x', 'I7_x', 'O21_3_x', 'O21_6_x',
                  'O21_12_x', 'O14_6_x', 'O7_3_x', 'O7_6_x', 'O7_12_x']
        self.y = ['B28_y', 'B21_y', 'B14_y', 'B7_y', 'I28_y', 'I21_y', 'I14_y', 'I7_y', 'O21_3_y', 'O21_6_y',
                  'O21_12_y', 'O14_6_y', 'O7_3_y', 'O7_6_y', 'O7_12_y']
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
            Tr_x, Tr_y, Te_x, Te_y = main.Imbal_sampling(self.normal_path, self.de_path, self.x, self.y,
                                                           self.imbal_ratio, self.split_ratio)

            '# Data generate by smote'
            G_x, G_y = main.Generate_data(Tr_x,Tr_y,2500,self.classes)

            '# Augmentation'
            Sum_Tr_x = np.concatenate((Tr_x, G_x))
            Sum_Tr_y = np.concatenate((Tr_y, G_y))

            '# Classification'
            Cls_tr_set = main.Custom_data(Sum_Tr_x, Sum_Tr_y)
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
            'C:\\Users\\com\\Desktop\\pytorch\\save_performance\\CWRU\\SMOTE\\1024\\12k_DE\\pre_recall_f1', self.csv_name)
        confusion_path = os.path.join(
            'C:\\Users\\com\\Desktop\\pytorch\\save_performance\\CWRU\\SMOTE\\1024\\12k_DE\\confusion', self.csv_name)

        Perform_Result = np.array(Perform_Result)
        df_1 = pd.DataFrame(Perform_Result)
        df_1.to_csv(pre_recall_f1_path, index=False, header=False)

        # confusion matrix 저장
        Confusion_Result = np.array(Confusion_Result)
        Confusion_Result = Confusion_Result.reshape((-1, 16))
        df_2 = pd.DataFrame(Confusion_Result)
        df_2.to_csv(confusion_path, index=False, header=False)

class Medium_Standard_SMOTE_7:
    def __init__(self, exper_num_, imbal_ratio,
                 lincls_ep, lincls_lr, csv_name):

        self.exper_num_ = exper_num_
        self.classes = [0, 1, 2, 3, 4, 5, 6]
        self.imbal_ratio = imbal_ratio
        self.split_ratio = 8
        self.normal_path = 'D:\\Data\\CWRU\\normalize\\5120\\Overlap_N_75'
        self.de_path = 'D:\\Data\\CWRU\\normalize\\5120\\12k_FE_6'
        self.x = ['B7_x', 'I7_x', 'O7_x', 'B21_x', 'I21_x', 'O21_x']
        self.y = ['B7_y', 'I7_y', 'O7_y', 'B21_y', 'I21_y', 'O21_y']
        self.imbal_ratio = imbal_ratio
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
            Tr_x, Tr_y, Te_x, Te_y = main.Imbal_sampling(self.normal_path, self.de_path, self.x, self.y,
                                                           self.imbal_ratio, self.split_ratio)

            '# Data generate by smote'
            G_x, G_y = main.Generate_data(Tr_x,Tr_y,500,self.classes)

            '# Augmentation'
            Sum_Tr_x = np.concatenate((Tr_x, G_x))
            Sum_Tr_y = np.concatenate((Tr_y, G_y))

            '# Classification'
            Cls_tr_set = main.Custom_data(Sum_Tr_x, Sum_Tr_y, 5120)
            Cls_tr_loader = DataLoader(Cls_tr_set, batch_size=64, shuffle=True)

            Cls_te_set = main.Custom_data(Te_x, Te_y, 5120)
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
            'C:\\Users\\com\\Desktop\\pytorch\\save_performance\\CWRU\\SMOTE\\1024\\12k_FE\\pre_recall_f1', self.csv_name)
        confusion_path = os.path.join(
            'C:\\Users\\com\\Desktop\\pytorch\\save_performance\\CWRU\\SMOTE\\1024\\12k_FE\\confusion', self.csv_name)

        Perform_Result = np.array(Perform_Result)
        df_1 = pd.DataFrame(Perform_Result)
        df_1.to_csv(pre_recall_f1_path, index=False, header=False)

        # confusion matrix 저장
        Confusion_Result = np.array(Confusion_Result)
        Confusion_Result = Confusion_Result.reshape((-1, 7))
        df_2 = pd.DataFrame(Confusion_Result)
        df_2.to_csv(confusion_path, index=False, header=False)

class Long_Standard_SMOTE_16:
    def __init__(self, exper_num_, imbal_ratio,
                 lincls_ep, lincls_lr, csv_name):

        self.exper_num_ = exper_num_
        self.classes = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
        self.imbal_ratio = imbal_ratio
        self.split_ratio = 8
        self.normal_path = 'D:\\Data\\CWRU\\normalize\\10240\\Overlap_N'
        self.de_path = 'D:\\Data\\CWRU\\normalize\\10240\\12k_DE'
        self.x = ['B28_x', 'B21_x', 'B14_x', 'B7_x', 'I28_x', 'I21_x', 'I14_x', 'I7_x', 'O21_3_x', 'O21_6_x',
                  'O21_12_x', 'O14_6_x', 'O7_3_x', 'O7_6_x', 'O7_12_x']
        self.y = ['B28_y', 'B21_y', 'B14_y', 'B7_y', 'I28_y', 'I21_y', 'I14_y', 'I7_y', 'O21_3_y', 'O21_6_y',
                  'O21_12_y', 'O14_6_y', 'O7_3_y', 'O7_6_y', 'O7_12_y']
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
            Tr_x, Tr_y, Te_x, Te_y = main.Imbal_sampling_2(self.normal_path, self.de_path, self.x, self.y,
                                                           self.imbal_ratio, self.split_ratio)

            '# Data generate by smote'
            G_x, G_y = main.Generate_data(Tr_x,Tr_y,100,self.classes)

            '# Augmentation'
            Sum_Tr_x = np.concatenate((Tr_x, G_x))
            Sum_Tr_y = np.concatenate((Tr_y, G_y))

            '# Classification'
            Cls_tr_set = main.Custom_data_2(Sum_Tr_x, Sum_Tr_y)
            Cls_tr_loader = DataLoader(Cls_tr_set, batch_size=64, shuffle=True)

            Cls_te_set = main.Custom_data_2(Te_x, Te_y)
            Cls_te_loader = DataLoader(Cls_te_set, batch_size=32, shuffle=True)

            Clssifier = main.Long_Lincls_16().to(device)
            confusion, precision, recall, f1 = Cnn.train_eval(Cls_tr_loader, Cls_te_loader, Clssifier, self.lincls_lr,
                                                              self.lincls_ep)

            perform = [precision, recall, f1]
            Perform_Result.append(perform)
            Confusion_Result.append(confusion)
            total_end_time = time.time() - exper_start_time
            print('1회 실험 소요된 시간 ... : {:.2f}'.format(total_end_time))

        pre_recall_f1_path = os.path.join(
            'C:\\Users\\com\\Desktop\\pytorch\\save_performance\\CWRU\\SMOTE\\10240\\12k_DE\\pre_recall_f1', self.csv_name)
        confusion_path = os.path.join(
            'C:\\Users\\com\\Desktop\\pytorch\\save_performance\\CWRU\\SMOTE\\10240\\12k_DE\\confusion', self.csv_name)

        Perform_Result = np.array(Perform_Result)
        df_1 = pd.DataFrame(Perform_Result)
        df_1.to_csv(pre_recall_f1_path, index=False, header=False)

        # confusion matrix 저장
        Confusion_Result = np.array(Confusion_Result)
        Confusion_Result = Confusion_Result.reshape((-1, 16))
        df_2 = pd.DataFrame(Confusion_Result)
        df_2.to_csv(confusion_path, index=False, header=False)

class Long_Standard_SMOTE_14:
    def __init__(self, exper_num_, imbal_ratio,
                 lincls_ep, lincls_lr, csv_name):

        self.exper_num_ = exper_num_
        self.classes = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]
        self.imbal_ratio = imbal_ratio
        self.split_ratio = 8
        self.normal_path = 'D:\\Data\\CWRU\\not_normalize\\10240\\Overlap_N'
        self.de_path = 'D:\\Data\\CWRU\\not_normalize\\10240\\12k_FE_14'
        self.x = ['B21_x','B14_x','B7_x','I21_x','I14_x','I7_x','O21_3_x','O21_6_x',
                  'O14_3_x','O14_6_x','O7_3_x','O7_6_x','O7_12_x']
        self.y = ['B21_y','B14_y','B7_y','I21_y','I14_y','I7_y','O21_3_y','O21_6_y',
                  'O14_3_y','O14_6_y','O7_3_y','O7_6_y','O7_12_y']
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
            Tr_x, Tr_y, Te_x, Te_y = main.Imbal_sampling_2(self.normal_path, self.de_path, self.x, self.y,
                                                           self.imbal_ratio, self.split_ratio)

            '# Data generate by smote'
            G_x, G_y = main.Generate_data(Tr_x,Tr_y,500,self.classes)

            '# Augmentation'
            Sum_Tr_x = np.concatenate((Tr_x, G_x))
            Sum_Tr_y = np.concatenate((Tr_y, G_y))

            '# Classification'
            Cls_tr_set = main.Custom_data_2(Sum_Tr_x, Sum_Tr_y)
            Cls_tr_loader = DataLoader(Cls_tr_set, batch_size=64, shuffle=True)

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
            'C:\\Users\\com\\Desktop\\pytorch\\save_performance\\CWRU\\SMOTE\\10240\\12k_FE\\pre_recall_f1', self.csv_name)
        confusion_path = os.path.join(
            'C:\\Users\\com\\Desktop\\pytorch\\save_performance\\CWRU\\SMOTE\\10240\\12k_FE\\confusion', self.csv_name)

        Perform_Result = np.array(Perform_Result)
        df_1 = pd.DataFrame(Perform_Result)
        df_1.to_csv(pre_recall_f1_path, index=False, header=False)

        # confusion matrix 저장
        Confusion_Result = np.array(Confusion_Result)
        Confusion_Result = Confusion_Result.reshape((-1, 14))
        df_2 = pd.DataFrame(Confusion_Result)
        df_2.to_csv(confusion_path, index=False, header=False)
