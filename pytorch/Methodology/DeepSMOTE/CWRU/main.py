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
import pytorch.Methodology.DeepSMOTE.CWRU.models as model
import pytorch.Methodology.DeepSMOTE.CWRU.utils as util
import pytorch.Methodology.DeepSMOTE.CWRU.train as tr
import pytorch.Methodology.DeepSMOTE.CWRU.oversampling as over

class DeepSMOTE_MLP:
    def __init__(self, exper_num_,imbal_ratio,
                 deep_batch, deep_ep, deep_lr,
                 cls_ep, cls_lr, csv_name):

        self.exper_num_ = exper_num_
        self.normal_path = 'D:\\Data\\CWRU\\not_normalize\\1024\\Overlap_N'
        self.faults_path = 'D:\\Data\\CWRU\\not_normalize\\1024\\12k_FE_6'
        self.x = ['B7_x', 'I7_x', 'O7_x', 'B21_x', 'I21_x', 'O21_x']
        self.y = ['B7_y', 'I7_y', 'O7_y', 'B21_y', 'I21_y', 'O21_y']
        self.imbal_ratio = imbal_ratio
        self.split_ratio = 8
        self.deep_batch = deep_batch
        self.deep_ep = deep_ep
        self.deep_lr = deep_lr
        self.enc_dir = 'C:\\Users\\com\\Desktop\\pytorch\\model\\save\\deepsmote\\encoder'
        self.dec_dir = 'C:\\Users\\com\\Desktop\\pytorch\\model\\save\\deepsmote\\decoder'
        self.cls_ep = cls_ep
        self.cls_lr = cls_lr
        self.pre_recall_f1_path = 'C:\\Users\\com\\Desktop\\pytorch\\save_performance\\DeepSMOTE\\CWUR\\pre_recall_f1'
        self.confusion_path = 'C:\\Users\\com\\Desktop\\pytorch\\save_performance\\DeepSMOTE\\CWUR\\confusion'
        self.AUROC_path = 'C:\\Users\\com\\Desktop\\pytorch\\save_performance\\DeepSMOTE\\CWUR\\AUROC'
        self.csv_name = csv_name

    def Run(self, model_name, fig_name):
        Perform_Result = []
        Confusion_Result = []
        AUROC_Result = []

        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        Enc = model.Encoder().to(device)
        Dec = model.Decoder().to(device)

        for exper_num in range(self.exper_num_):
            self.deepsmote = f'{model_name}_{exper_num +1}.pth'
            self.fig = f'{fig_name}_{exper_num + 1}.png'  # figure name

            print(f'{exper_num + 1}번째 {model_name} 실험 진행중입니다 ==============================================================')

            exper_start_time = time.time()

            '# Data Sampling(for class imbalance)'
            Tr_x, Tr_y, Te_x, Te_y = util.Data_sampling(self.normal_path, self.faults_path, self.x, self.y, self.imbal_ratio, self.split_ratio)

            '# DeepSMOTE Train'
            tr.DeepSMOTE_train(Tr_x, Tr_y, self.deep_batch, device, Enc, Dec,
                               self.deep_lr, self.deep_ep,
                               self.enc_dir, self.dec_dir, self.deepsmote)

            '# Augmentation'
            G_x, G_y = over.Oversamp_z(Tr_x,Tr_y,self.enc_dir,self.dec_dir,self.deepsmote,Enc,Dec,device,
                                       generated_num=25, k=5)

            Sum_tr_x, Sum_tr_y = np.concatenate([Tr_x,G_x]),np.concatenate([Tr_y,G_y])

            '# Classification'
            Cls_tr_set = tr.Custom_data(Sum_tr_x, Sum_tr_y)
            Cls_tr_loader = DataLoader(Cls_tr_set, batch_size=64, shuffle=True)

            Cls_te_set = tr.Custom_data(Te_x, Te_y)
            Cls_te_loader = DataLoader(Cls_te_set, batch_size=32, shuffle=True)

            Classifier_ = model.Classifier().to(device)
            confusion, precision, recall, f1 = tr.Pre_recall_f1(Cls_tr_loader, Cls_te_loader,
                                                                Classifier_, device, self.cls_lr, self.cls_ep)

            perform = [precision, recall, f1]
            Perform_Result.append(perform)
            Confusion_Result.append(confusion)

            '#5-2 AUROC'
            auroc = tr.AUROC(Sum_tr_x, Sum_tr_y, Te_x, Te_y)
            AUROC_Result.append(auroc)

            total_end_time = time.time() - exper_start_time
            print('1회 실험 소요된 시간 ... : {:.2f}'.format(total_end_time))

        pre_recall_f1_path, confusion_path, AUROC_path = self.pre_recall_f1_path, self.confusion_path, self.AUROC_path

        for path in [pre_recall_f1_path, confusion_path, AUROC_path]:
            os.makedirs(path, exist_ok=True)

        # precision, recall, f1-score 저장 / to_csv(경로+csv파일명)
        Perform_Result = np.array(Perform_Result)
        df_1 = pd.DataFrame(Perform_Result)
        df_1.to_csv(os.path.join(pre_recall_f1_path, self.csv_name), index=False, header=False)

        # confusion matrix 저장
        Confusion_Result = np.array(Confusion_Result)
        Confusion_Result = Confusion_Result.reshape((-1, 7))
        df_2 = pd.DataFrame(Confusion_Result)
        df_2.to_csv(os.path.join(confusion_path, self.csv_name), index=False, header=False)

        # AUROC 저장
        AUROC_Result = np.array(AUROC_Result)
        df_3 = pd.DataFrame(AUROC_Result)
        df_3.to_csv(os.path.join(AUROC_path, self.csv_name), index=False, header=False)

