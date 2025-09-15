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
import IMS.comparison_group.SMOTE.Main as main
import model.structure.CNN as Cnn

torch.cuda.empty_cache() #gpu 캐시 데이터 삭제 - gpu out-of-memory 해결
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
# warnings.filterwarnings(action='ignore') #userwarning 감추기

class SMOTE_:
    def __init__(self, exper_num_, imbal_ratio,
                 lincls_ep, lincls_lr, csv_name):

        self.exper_num_ = exper_num_
        self.classes = [0, 1, 2]
        self.imbal_ratio = imbal_ratio
        self.split_ratio = 8
        self.normal_path = 'C:\\Users\\com\\Desktop\\IMS\\IMS dataset\\10240\\Not_Normalize\\N'
        self.fault_path = 'C:\\Users\\com\\Desktop\\IMS\\IMS dataset\\10240\\Not_Normalize\\Fault'
        self.x = ['I_x', 'B_x']
        self.y = ['I_y', 'B_y']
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
            Tr_x, Tr_y, Te_x, Te_y = main.Imbal_sampling_2(self.normal_path, self.fault_path, self.x, self.y,
                                                           self.imbal_ratio, self.split_ratio)

            '# Data generate by smote'
            G_x, G_y = main.Generate_data(Tr_x,Tr_y,2000,self.classes)

            '# Augmentation'
            Sum_Tr_x = np.concatenate((Tr_x, G_x))
            Sum_Tr_y = np.concatenate((Tr_y, G_y))

            '# Classification'
            Cls_tr_set = main.Custom_data(Sum_Tr_x, Sum_Tr_y,10240)
            Cls_tr_loader = DataLoader(Cls_tr_set, batch_size=64, shuffle=True)

            Cls_te_set = main.Custom_data(Te_x, Te_y,10240)
            Cls_te_loader = DataLoader(Cls_te_set, batch_size=32, shuffle=True)

            Clssifier = main.Long_Lincls(class_num=3).to(device)
            confusion, precision, recall, f1 = Cnn.train_eval(Cls_tr_loader, Cls_te_loader, Clssifier, self.lincls_lr,
                                                              self.lincls_ep)

            perform = [precision, recall, f1]
            Perform_Result.append(perform)
            Confusion_Result.append(confusion)
            total_end_time = time.time() - exper_start_time
            print('1회 실험 소요된 시간 ... : {:.2f}'.format(total_end_time))

        pre_recall_f1_path = os.path.join(
            'C:\\Users\\com\\Desktop\\pytorch\\save_performance\\IMS\\SMOTE\\10240\\pre_recall_f1', self.csv_name)
        confusion_path = os.path.join(
            'C:\\Users\\com\\Desktop\\pytorch\\save_performance\\IMS\\SMOTE\\10240\\confusion', self.csv_name)
        Perform_Result = np.array(Perform_Result)
        df_1 = pd.DataFrame(Perform_Result)
        df_1.to_csv(pre_recall_f1_path, index=False, header=False)

        # confusion matrix 저장
        Confusion_Result = np.array(Confusion_Result)
        Confusion_Result = Confusion_Result.reshape((-1, 3))
        df_2 = pd.DataFrame(Confusion_Result)
        df_2.to_csv(confusion_path, index=False, header=False)