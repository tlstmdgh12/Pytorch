import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import Dataset,DataLoader,random_split
import pandas as pd
import numpy as np
import copy
import tqdm
import warnings
import time
import MoCo.MoCo_mnist.models as models
import MoCo.MoCo_mnist.comparison_group.SMOTE_based.Main_SMOTE as main
import model.structure.CNN as Cnn

torch.cuda.empty_cache() #gpu 캐시 데이터 삭제 - gpu out-of-memory 해결
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
warnings.filterwarnings(action='ignore') #userwarning 감추기


class Standard_SMOTE_mnist:
    def __init__(self, exper_num_, mj_class, imbal_ratio,
                 lincls_epochs, csv_name):

        self.exper_num_ = exper_num_
        self.classes = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
        self.mj_class = mj_class
        self.imbal_ratio = imbal_ratio
        self.model_path = 'D:\\MoCo\\mnist\\model'  # model 상위 경로 / model은 한 폴더 전부 저장
        self.plt_dir = 'D:\\MoCo\\mnist\\plot\\SMOTE_based'
        self.lincls_epochs = lincls_epochs
        self.csv_name = csv_name

    def Run(self,exper_name, fig_name):

        Perform_Result = []
        Confusion_Result = []

        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))])

        Tr_mnist = datasets.MNIST('./', train=True, download=True, transform=transform)
        Te_mnist = datasets.MNIST('./', train=False, download=True, transform=transform)

        for exper_num in range(self.exper_num_):

            self.fig = f'{fig_name}_{exper_num+1}.png'

            print(f'{exper_num + 1}번째 {exper_name} 실험 진행중입니다 ==============================================================')

            exper_start_time = time.time()

            '#1 Sampling for class imbalance'
            Tr_x, Tr_y = main.Class_imbal(Tr_mnist, self.classes, self.mj_class, self.imbal_ratio)
            Tr_x = Tr_x.reshape(-1, 784)

            Te_x, Te_y = main.Class_imbal(Te_mnist, self.classes, self.mj_class, self.imbal_ratio)
            Te_x = Te_x.reshape(-1, 784)

            '#2 Data generate by smote'
            All_G_x, All_G_y = main.Generate_data(Tr_x,Tr_y,4900,self.classes)

            '#3 Augmentation'
            Sum_Tr_x = np.concatenate((Tr_x, All_G_x))
            Sum_Tr_y = np.concatenate((Tr_y, All_G_y))

            '#4 Loader'
            Trainset = Cnn.Custom_data(Sum_Tr_x, Sum_Tr_y)
            Train_loader = DataLoader(Trainset, batch_size=64, shuffle=True)

            Testset = Cnn.Custom_data(Te_x, Te_y)
            Test_loader = DataLoader(Testset, batch_size=32, shuffle=True)  # 기존 batch 32

            '#5 Lincls'
            lincls_ = main.Lincls().to(device)

            confusion, precision, recall, f1 = Cnn.train_eval(Train_loader, Test_loader, lincls_, 1e-4, self.lincls_epochs)

            perform = [precision, recall, f1]

            Perform_Result.append(perform)
            Confusion_Result.append(confusion)
            total_end_time = time.time() - exper_start_time
            print('1회 실험 소요된 시간 ... : {:.2f}'.format(total_end_time))

        pre_recall_f1_path = os.path.join('D:\\MoCo\\mnist\\comparsion_model\\SMOTE_based\\pre_recall_f1',
                                          self.csv_name)
        confusion_path = os.path.join('D:\\MoCo\\mnist\\comparsion_model\\SMOTE_based\\confusion',
                                      self.csv_name)

        Perform_Result = np.array(Perform_Result)
        df_1 = pd.DataFrame(Perform_Result)
        df_1.to_csv(pre_recall_f1_path, index=False, header=False)

        # confusion matrix 저장
        Confusion_Result = np.array(Confusion_Result)
        Confusion_Result = Confusion_Result.reshape((-1, 10))
        df_2 = pd.DataFrame(Confusion_Result)
        df_2.to_csv(confusion_path, index=False, header=False)
