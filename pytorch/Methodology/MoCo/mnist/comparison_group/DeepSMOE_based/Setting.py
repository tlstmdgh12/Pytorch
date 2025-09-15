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


class DeepSMOTE_mnist:
    def __init__(self,exper_num_, mj_class, imbal_ratio,
                 deep_batch, deep_ep, deep_lr,
                 lincls_ep, csv_name):

        self.exper_num_ = exper_num_                      # exper_num_ = 전체 실험 횟수
        self.classes = { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9 }
        self.mj_class = mj_class
        self.imbal_ratio = imbal_ratio
        self.deep_batch = deep_batch
        self.deep_ep = deep_ep
        self.deep_lr = deep_lr
        self.lincls_ep = lincls_ep
        self.csv_name = csv_name


    def Run(self, exper_name, fig_name):

        Perform_Result = []
        Confusion_Result = []

        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))])

        Tr_mnist = datasets.MNIST('./', train=True, download=True, transform=transform)
        Te_mnist = datasets.MNIST('./', train=False, download=True, transform=transform)

        for exper_num in range(self.exper_num_):

            self.fig = f'{fig_name}_{exper_num + 1}.png'  # figure name

            print(f'{exper_num + 1}번째 {exper_name} 실험 진행중입니다 ==============================================================')

            exper_start_time = time.time()

            '# Data Sampling(class imbal로 만들기)'
            Tr_x, Tr_y = main.Class_imbal(Tr_mnist, self.classes, self.mj_class, self.imbal_ratio)
            Te_x, Te_y = main.Class_imbal(Te_mnist, self.classes, self.mj_class, self.imbal_ratio)

            Deep_trainset = main.Deep_Mnist_Custom_Data(Tr_x, Tr_y)
            Deep_trainloder = DataLoader(Deep_trainset, batch_size=64, shuffle=True)

            '# DeepSMOTE Train'
            Enc = main.Encoder().to(device)
            Dec = main.Decoder().to(device)

            main.Deep_train(device,Enc, Dec, self.deep_lr, self.deep_ep, 64, Tr_x, Tr_y, Deep_trainloder)

            '# Augmentation'
            enc_model = 'Trained_enc.pth'
            dec_model = 'Trained_dec.pth'

            G_x, G_y = main.Agumentation(device,Enc, Dec, Tr_x, Tr_y, enc_model, dec_model, 5000, k=5, mj_class=self.mj_class)

            Sum_tr_x, Sum_tr_y = np.concatenate((Tr_x, G_x)), np.concatenate((Tr_y, G_y))
            Sum_tr_x, Sum_tr_y = torch.FloatTensor(Sum_tr_x), torch.LongTensor(Sum_tr_y)

            Lincls_tr_set, Lincls_te_set = main.Deep_Mnist_Custom_Data(Sum_tr_x, Sum_tr_y), main.Deep_Mnist_Custom_Data(Te_x, Te_y)
            Lincls_tr_loader, Lincls_te_loader = DataLoader(Lincls_tr_set, batch_size=64, shuffle=True), DataLoader(
                Lincls_te_set, batch_size=32, shuffle=True)

            '# Linear Classificaiton'
            Lincls_ = main.Lincls().to(device)

            confusion, precision, recall, f1 = Cnn.train_eval(Lincls_tr_loader, Lincls_te_loader, Lincls_, 1e-4, self.lincls_ep)

            perform = [precision, recall, f1]

            Perform_Result.append(perform)
            Confusion_Result.append(confusion)
            total_end_time = time.time() - exper_start_time
            print('1회 실험 소요된 시간 ... : {:.2f}'.format(total_end_time))

        pre_recall_f1_path = os.path.join('D:\\MoCo\\mnist\\comparsion_model\\DeepSMOTE_based', self.csv_name)
        confusion_path = os.path.join('D:\\MoCo\\mnist\\comparsion_model\\DeepSMOTE_based\\confusion', self.csv_name)

        Perform_Result = np.array(Perform_Result)
        df_1 = pd.DataFrame(Perform_Result)
        df_1.to_csv(pre_recall_f1_path, index=False, header=False)

        # confusion matrix 저장
        Confusion_Result = np.array(Confusion_Result)
        Confusion_Result = Confusion_Result.reshape((-1, 10))
        df_2 = pd.DataFrame(Confusion_Result)
        df_2.to_csv(confusion_path, index=False, header=False)
