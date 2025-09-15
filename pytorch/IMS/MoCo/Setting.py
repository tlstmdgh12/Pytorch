import torch
import warnings
import MoCo.models as model
import IMS.MoCo.Main as main
import time
import os
import copy
import warnings
import model.structure.CNN as Cnn
import model.structure.DeepSMOTE as Deep
import numpy as np
import math
import pandas as pd
from torch.utils.data import Dataset,DataLoader
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
torch.cuda.empty_cache() #gpu 캐시 데이터 삭제 - gpu out-of-memory 해결


class MoCo_IMS_mi_3:
    def __init__(self, exper_num_, imbal_ratio, K,
                 moco_batch_size, moco_epochs, moco_lr,moco_save_loss,
                 lincls_ep,lincls_lr,csv_name):

        self.exper_num_ = exper_num_
        self.normal_path = 'C:\\Users\\com\\Desktop\\IMS\\IMS dataset\\10240\\Not_Normalize\\N'
        self.fault_path = 'C:\\Users\\com\\Desktop\\IMS\\IMS dataset\\10240\\Not_Normalize\\Fault'
        self.x = ['I_x', 'B_x']
        self.y = ['I_y', 'B_y']
        self.imbal_ratio = imbal_ratio
        self.split_ratio = 8
        self.K = K  # K = queue(dictionary) size
        self.moco_batch_size = moco_batch_size
        self.moco_epochs = moco_epochs
        self.moco_lr = moco_lr
        self.moco_save_loss = moco_save_loss
        self.model_path = 'C:\\Users\\com\\Desktop\\pytorch\\model\\save\\moco'  # model 상위 경로 / model은 한 폴더 전부 저장
        self.plt_dir = 'C:\\Users\\com\\Desktop\\pytorch\\plot\\moco'           # plot 상위 경로
        self.lincls_ep = lincls_ep
        self.lincls_lr = lincls_lr
        self.csv_name = csv_name


    def Run(self, model_name, fig_name):
        Perform_Result = []
        Confusion_Result = []

        # Enc = main.Long_Encoder().to(device)

        for exper_num in range(self.exper_num_):
            self.moco = f'{model_name}_{exper_num + 1}.pth'  # model name
            self.fig = f'{fig_name}_{exper_num + 1}.png'     # figure name

            exper_start_time = time.time()

            print(f'{exper_num + 1}번째 {model_name} 실험 진행중입니다 ===========================================================')

            '#1 Sampling'
            moco_x, moco_y, Tr_x, Tr_y, Te_x, Te_y = main.Imbal_sampling_2_mi(self.normal_path, self.fault_path, self.x, self.y,self.imbal_ratio, self.split_ratio)

            query, key = main.Augmentation(Tr_x,std_ratio=0.3)

            print('Sampling done')

            '#2 MoCo pre-train'
            model_q = main.Long_Encoder().to(device)
            model_k = copy.deepcopy(model_q)

            main.Long_MoCo_train(query, key, model_q, model_k, device, self.K,100,self.moco_batch_size,
                              self.moco_lr, self.moco_epochs, self.model_path, self.moco,
                              self.moco_save_loss, temp=0.07)  # self.model = model_name

            '#4 latent plot 저장'
            # moco.latent(exper_num, Te_x, Te_y, model_q,self.model_path,  self.moco, self.plt_dir, self.fig)

            '#5 Oversampling - MJ_train 갯수만큼'
            G_z, G_y = main.latent_Oversamp_3(model_q, moco_x, moco_y, self.moco,2500, 5)

            '#6 Tr_x,te_x의 latent z 구하기'
            tr_z = main.latent_tr_2(Tr_x,model_q,self.moco,100)
            te_z = main.latent_te_2(Te_x,model_q,self.moco,100)

            # augmentation
            Sum_Train_z = np.concatenate((tr_z, G_z))
            Sum_Train_y = np.concatenate((Tr_y, G_y))

            '#7 Classification perform check'
            # Classification용 Data loader
            trainset = Cnn.Custom_data(Sum_Train_z, Sum_Train_y)
            Train_loader = DataLoader(trainset, batch_size=64, shuffle=True)

            testset = Cnn.Custom_data(te_z, Te_y)
            Test_loader = DataLoader(testset, batch_size=32, shuffle=True)

            # CNN 구조 불러오기
            lincls = main.Latent_lincls(class_num=3).to(device)

            # CNN Train ~ eval 까지 한번에
            confusion, precision, recall, f1 = Cnn.train_eval(Train_loader, Test_loader, lincls, self.lincls_lr, self.lincls_ep)

            perform = [precision, recall, f1]

            Perform_Result.append(perform)
            Confusion_Result.append(confusion)

            total_end_time = time.time() - exper_start_time
            print('1회 실험 소요된 시간 ... : {:.2f}'.format(total_end_time))

            # presicison, recall, f1 저장
        pre_recall_f1_path = os.path.join(
            'C:\\Users\\com\\Desktop\\pytorch\\save_performance\\IMS\\MoCo\\10240\\pre_recall_f1',
            self.csv_name)
        confusion_path = os.path.join('C:\\Users\\com\\Desktop\\pytorch\\save_performance\\IMS\\MoCo\\10240\\confusion',
            self.csv_name)

        Perform_Result = np.array(Perform_Result)
        df_1 = pd.DataFrame(Perform_Result)
        df_1.to_csv(pre_recall_f1_path, index=False, header=False)

        # confusion matrix 저장
        Confusion_Result = np.array(Confusion_Result)
        Confusion_Result = Confusion_Result.reshape((-1, 3))
        df_2 = pd.DataFrame(Confusion_Result)
        df_2.to_csv(confusion_path, index=False, header=False)

class MoCo_IMS_mi_3_1024:
    def __init__(self, exper_num_, imbal_ratio, K,
                 moco_batch_size, moco_epochs, moco_lr,moco_save_loss,
                 lincls_ep,lincls_lr,csv_name):

        self.exper_num_ = exper_num_
        self.normal_path = 'C:\\Users\\com\\Desktop\\IMS\\IMS dataset\\10240\\Not_Normalize\\N'
        self.fault_path = 'C:\\Users\\com\\Desktop\\IMS\\IMS dataset\\10240\\Not_Normalize\\Fault'
        self.x = ['I_x', 'B_x']
        self.y = ['I_y', 'B_y']
        self.imbal_ratio = imbal_ratio
        self.split_ratio = 8
        self.K = K  # K = queue(dictionary) size
        self.moco_batch_size = moco_batch_size
        self.moco_epochs = moco_epochs
        self.moco_lr = moco_lr
        self.moco_save_loss = moco_save_loss
        self.model_path = 'C:\\Users\\com\\Desktop\\pytorch\\model\\save\\moco'  # model 상위 경로 / model은 한 폴더 전부 저장
        self.plt_dir = 'C:\\Users\\com\\Desktop\\pytorch\\plot\\moco'           # plot 상위 경로
        self.lincls_ep = lincls_ep
        self.lincls_lr = lincls_lr
        self.csv_name = csv_name


    def Run(self, model_name, fig_name):
        Perform_Result = []
        Confusion_Result = []

        # Enc = main.Long_Encoder().to(device)

        for exper_num in range(self.exper_num_):
            self.moco = f'{model_name}_{exper_num + 1}.pth'  # model name
            self.fig = f'{fig_name}_{exper_num + 1}.png'     # figure name

            exper_start_time = time.time()

            print(f'{exper_num + 1}번째 {model_name} 실험 진행중입니다 ===========================================================')

            '#1 Sampling'
            moco_x, moco_y, Tr_x, Tr_y, Te_x, Te_y = main.Imbal_sampling_mi(self.normal_path, self.fault_path, self.x, self.y,self.imbal_ratio, self.split_ratio)

            query, key = main.Augmentation(moco_x,std_ratio=0.4)

            print('Sampling done')

            '#2 MoCo pre-train'
            model_q = main.Long_Encoder_2().to(device)
            model_k = copy.deepcopy(model_q)

            main.Long_MoCo_train(query, key, model_q, model_k, device, self.K,1024,self.moco_batch_size,
                              self.moco_lr, self.moco_epochs, self.model_path, self.moco,
                              self.moco_save_loss, temp=0.07)  # self.model = model_name

            '#4 latent plot 저장'
            # moco.latent(exper_num, Te_x, Te_y, model_q,self.model_path,  self.moco, self.plt_dir, self.fig)

            '#5 Oversampling - MJ_train 갯수만큼'
            G_z, G_y = main.latent_Oversamp_3(model_q, moco_x, moco_y, self.moco,2400, 5)

            '#6 Tr_x,te_x의 latent z 구하기'
            tr_z = main.latent_tr_2(Tr_x,model_q,self.moco,z_dim=1024)
            te_z = main.latent_te_2(Te_x,model_q,self.moco,z_dim=1024)

            # augmentation
            Sum_Train_z = np.concatenate((tr_z, G_z))
            Sum_Train_y = np.concatenate((Tr_y, G_y))

            '#7 Classification perform check'
            # Classification용 Data loader
            trainset = Cnn.Custom_data_1024(Sum_Train_z, Sum_Train_y)
            Train_loader = DataLoader(trainset, batch_size=64, shuffle=True)

            testset = Cnn.Custom_data_1024(te_z, Te_y)
            Test_loader = DataLoader(testset, batch_size=32, shuffle=True)

            # CNN 구조 불러오기
            lincls = main.Latent_lincls_1024().to(device)

            # CNN Train ~ eval 까지 한번에
            confusion, precision, recall, f1 = Cnn.train_eval(Train_loader, Test_loader, lincls, self.lincls_lr, self.lincls_ep)

            perform = [precision, recall, f1]

            Perform_Result.append(perform)
            Confusion_Result.append(confusion)

            total_end_time = time.time() - exper_start_time
            print('1회 실험 소요된 시간 ... : {:.2f}'.format(total_end_time))

            # presicison, recall, f1 저장
        pre_recall_f1_path = os.path.join(
            'C:\\Users\\com\\Desktop\\pytorch\\save_performance\\IMS\\MoCo\\10240\\pre_recall_f1',
            self.csv_name)
        confusion_path = os.path.join('C:\\Users\\com\\Desktop\\pytorch\\save_performance\\IMS\\MoCo\\10240\\confusion',
            self.csv_name)

        Perform_Result = np.array(Perform_Result)
        df_1 = pd.DataFrame(Perform_Result)
        df_1.to_csv(pre_recall_f1_path, index=False, header=False)

        # confusion matrix 저장
        Confusion_Result = np.array(Confusion_Result)
        Confusion_Result = Confusion_Result.reshape((-1, 3))
        df_2 = pd.DataFrame(Confusion_Result)
        df_2.to_csv(confusion_path, index=False, header=False)




