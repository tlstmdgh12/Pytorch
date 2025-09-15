import torch
import warnings
import MoCo.models as model
import CWRU.Code.Moco.Main as main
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
torch.cuda.empty_cache() #gpu 캐시 데이터 삭제 - gpu out-of-memory 해결

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
warnings.filterwarnings(action='ignore') #userwarning 감추기


'#signal len 1024 - moco만 train 후 latent에서 oversamp'
class MoCo_CWRU_6:
    def __init__(self, exper_num_, imbal_ratio, K,
                 moco_batch_size, moco_epochs, moco_lr,moco_save_loss,
                 lincls_ep,lincls_lr,csv_name):

        self.exper_num_ = exper_num_
        self.normal_path = 'D:\\Data\\CWRU\\normalize\\1024\\Overlap_N'
        self.de_path = 'D:\\Data\\CWRU\\normalize\\1024\\12k_DE_6'
        self.x = ['B_x', 'I_x', 'O3_x', 'O6_x', 'O12_x']
        self.y = ['B_y', 'I_y', 'O3_y', 'O6_y', 'O12_y']
        self.imbal_ratio = imbal_ratio
        self.split_ratio = 8
        self.K = K  # K = queue(dictionary) size
        self.moco_batch_size = moco_batch_size
        self.moco_epochs = moco_epochs
        self.moco_lr = moco_lr
        self.moco_save_loss = moco_save_loss
        self.model_path = 'C:\\Users\\com\\Desktop\\pytorch\\model\\save\\moco'  # model 상위 경로 / model은 한 폴더 전부 저장
        self.plt_dir = 'C:\\Users\\com\\Desktop\\pytorch\\plot\\moco'  # plot 상위 경로
        self.lincls_ep = lincls_ep
        self.lincls_lr = lincls_lr
        self.csv_name = csv_name


    def Run(self, model_name, fig_name):
        Perform_Result = []
        Confusion_Result = []

        Enc = main.Encoder().to(device)

        for exper_num in range(self.exper_num_):
            self.moco = f'{model_name}_{exper_num + 1}.pth'  # model name
            self.fig = f'{fig_name}_{exper_num + 1}.png'     # figure name

            exper_start_time = time.time()

            print(f'{exper_num + 1}번째 MoCo 실험 진행중입니다 ===========================================================')

            '#1 Sampling'
            Tr_x, Tr_y, Te_x, Te_y = main.Imbal_sampling(self.normal_path, self.de_path, self.x, self.y,self.imbal_ratio, self.split_ratio)

            query, key = main.Augmentation(Tr_x,std_ratio=0.3)

            print('Sampling done')

            '#2 MoCo pre-train'
            model_q = main.Encoder().to(device)
            model_k = copy.deepcopy(model_q)

            main.MoCo_train(query, key, model_q, model_k, device, self.K,self.moco_batch_size,
                              self.moco_lr, self.moco_epochs, self.model_path, self.moco,
                              self.moco_save_loss, temp=0.07)  # self.model = model_name

            '#4 latent plot 저장'
            moco.latent_(exper_num, Te_x, Te_y, model_q,self.model_path,  self.moco, self.plt_dir, self.fig)

            '#5 Oversampling - MJ_train 갯수만큼'
            G_z, G_y = main.latent_Oversamp_6(Enc, Tr_x, Tr_y, self.moco, 1000, 5)

            '#6 Tr_x,te_x의 latent z 구하기'
            tr_z = main.latent_tr(Tr_x,Enc,self.moco)
            te_z = main.latent_te(Te_x,Enc,self.moco)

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
            lincls = main.Latent_lincls_6().to(device)

            # CNN Train ~ eval 까지 한번에
            confusion, precision, recall, f1 = Cnn.train_eval(Train_loader, Test_loader, lincls, self.lincls_lr, self.lincls_ep)

            perform = [precision, recall, f1]

            Perform_Result.append(perform)
            Confusion_Result.append(confusion)

            total_end_time = time.time() - exper_start_time
            print('1회 실험 소요된 시간 ... : {:.2f}'.format(total_end_time))

            # presicison, recall, f1 저장
        pre_recall_f1_path = os.path.join(
            'C:\\Users\\com\\Desktop\\pytorch\\save_performance\\CWRU\\MoCo\\12k_DE\\pre_recall_f1',
            self.csv_name)
        confusion_path = os.path.join('C:\\Users\\com\\Desktop\\pytorch\\save_performance\\CWRU\\MoCo\\12k_DE\\confusion',
            self.csv_name)

        Perform_Result = np.array(Perform_Result)
        df_1 = pd.DataFrame(Perform_Result)
        df_1.to_csv(pre_recall_f1_path, index=False, header=False)

        # confusion matrix 저장
        Confusion_Result = np.array(Confusion_Result)
        Confusion_Result = Confusion_Result.reshape((-1, 6))
        df_2 = pd.DataFrame(Confusion_Result)
        df_2.to_csv(confusion_path, index=False, header=False)

class MoCo_CWRU_16:
    def __init__(self, exper_num_, imbal_ratio, K,
                 moco_batch_size, moco_epochs, moco_lr,moco_save_loss,
                 lincls_ep,lincls_lr,csv_name):

        self.exper_num_ = exper_num_
        self.normal_path = 'D:\\Data\\CWRU\\normalize\\1024\\Overlap_N'
        self.de_path = 'D:\\Data\\CWRU\\normalize\\1024\\12k_DE_16'
        self.x = ['B28_x','B21_x','B14_x','B7_x','I28_x','I21_x','I14_x','I7_x','O21_3_x','O21_6_x',
                     'O21_12_x','O14_6_x','O7_3_x','O7_6_x','O7_12_x']
        self.y = ['B28_y','B21_y','B14_y','B7_y','I28_y','I21_y','I14_y','I7_y','O21_3_y','O21_6_y',
                    'O21_12_y','O14_6_y','O7_3_y','O7_6_y','O7_12_y']
        self.imbal_ratio = imbal_ratio
        self.split_ratio = 8
        self.K = K  # K = queue(dictionary) size
        self.moco_batch_size = moco_batch_size
        self.moco_epochs = moco_epochs
        self.moco_lr = moco_lr
        self.moco_save_loss = moco_save_loss
        self.model_path = 'C:\\Users\\com\\Desktop\\pytorch\\model\\save\\moco'  # model 상위 경로 / model은 한 폴더 전부 저장
        self.plt_dir = 'C:\\Users\\com\\Desktop\\pytorch\\plot\\moco'  # plot 상위 경로
        self.lincls_ep = lincls_ep
        self.lincls_lr = lincls_lr
        self.csv_name = csv_name


    def Run(self, model_name, fig_name):
        Perform_Result = []
        Confusion_Result = []

        Enc = main.Encoder().to(device)

        for exper_num in range(self.exper_num_):
            self.moco = f'{model_name}_{exper_num + 1}.pth'  # model name
            self.fig = f'{fig_name}_{exper_num + 1}.png'     # figure name

            exper_start_time = time.time()

            print(f'{exper_num + 1}번째 MoCo 실험 진행중입니다 ===========================================================')

            '#1 Sampling'
            Tr_x, Tr_y, Te_x, Te_y = main.Imbal_sampling(self.normal_path, self.de_path, self.x, self.y,self.imbal_ratio, self.split_ratio)

            query, key = main.Augmentation(Tr_x,std_ratio=0.3)

            print('Sampling done')

            '#2 MoCo pre-train'
            model_q = main.Encoder().to(device)
            model_k = copy.deepcopy(model_q)

            main.MoCo_train(query, key, model_q, model_k, device, self.K,self.moco_batch_size,
                              self.moco_lr, self.moco_epochs, self.model_path, self.moco,
                              self.moco_save_loss, temp=0.07)  # self.model = model_name

            '#4 latent plot 저장'
            # moco.latent(exper_num, Te_x, Te_y, model_q,self.model_path,  self.moco, self.plt_dir, self.fig)

            '#5 Oversampling - MJ_train 갯수만큼'
            G_z, G_y = main.latent_Oversamp_16(Enc, Tr_x, Tr_y, self.moco, 5000, 5)

            '#6 Tr_x,te_x의 latent z 구하기'
            tr_z = main.latent_tr(Tr_x,Enc,self.moco)
            te_z = main.latent_te(Te_x,Enc,self.moco)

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
            lincls = main.Latent_lincls_16().to(device)

            # CNN Train ~ eval 까지 한번에
            confusion, precision, recall, f1 = Cnn.train_eval(Train_loader, Test_loader, lincls, self.lincls_lr, self.lincls_ep)

            perform = [precision, recall, f1]

            Perform_Result.append(perform)
            Confusion_Result.append(confusion)

            total_end_time = time.time() - exper_start_time
            print('1회 실험 소요된 시간 ... : {:.2f}'.format(total_end_time))

            # presicison, recall, f1 저장
        pre_recall_f1_path = os.path.join(
            'C:\\Users\\com\\Desktop\\pytorch\\save_performance\\CWRU\\MoCo\\12k_DE\\pre_recall_f1',
            self.csv_name)
        confusion_path = os.path.join('C:\\Users\\com\\Desktop\\pytorch\\save_performance\\CWRU\\MoCo\\12k_DE\\confusion',
            self.csv_name)

        Perform_Result = np.array(Perform_Result)
        df_1 = pd.DataFrame(Perform_Result)
        df_1.to_csv(pre_recall_f1_path, index=False, header=False)

        # confusion matrix 저장
        Confusion_Result = np.array(Confusion_Result)
        Confusion_Result = Confusion_Result.reshape((-1, 16))
        df_2 = pd.DataFrame(Confusion_Result)
        df_2.to_csv(confusion_path, index=False, header=False)


class MoCo_CWRU_mi_6:
    def __init__(self, exper_num_, imbal_ratio, K,
                 moco_batch_size, moco_epochs, moco_lr,moco_save_loss,
                 lincls_ep,lincls_lr,csv_name):

        self.exper_num_ = exper_num_
        self.normal_path = 'D:\\Data\\CWRU\\normalize\\1024\\Overlap_N'
        self.de_path = 'D:\\Data\\CWRU\\normalize\\1024\\12k_DE_6'
        self.x = ['B_x', 'I_x', 'O3_x', 'O6_x', 'O12_x']
        self.y = ['B_y', 'I_y', 'O3_y', 'O6_y', 'O12_y']
        self.imbal_ratio = imbal_ratio
        self.split_ratio = 8
        self.K = K  # K = queue(dictionary) size
        self.moco_batch_size = moco_batch_size
        self.moco_epochs = moco_epochs
        self.moco_lr = moco_lr
        self.moco_save_loss = moco_save_loss
        self.model_path = 'C:\\Users\\com\\Desktop\\pytorch\\model\\save\\moco'  # model 상위 경로 / model은 한 폴더 전부 저장
        self.plt_dir = 'C:\\Users\\com\\Desktop\\pytorch\\plot\\moco'  # plot 상위 경로
        self.lincls_ep = lincls_ep
        self.lincls_lr = lincls_lr
        self.csv_name = csv_name


    def Run(self, model_name, fig_name):
        Perform_Result = []
        Confusion_Result = []

        Enc = main.Encoder_2().to(device)

        for exper_num in range(self.exper_num_):
            self.moco = f'{model_name}_{exper_num + 1}.pth'  # model name
            self.fig = f'{fig_name}_{exper_num + 1}.png'     # figure name

            exper_start_time = time.time()

            print(f'{exper_num + 1}번째 MoCo 실험 진행중입니다 ===========================================================')

            '#1 Sampling'
            moco_x, moco_y, Tr_x, Tr_y, Te_x, Te_y = main.Imbal_sampling_mi(self.normal_path, self.de_path, self.x, self.y,self.imbal_ratio, self.split_ratio)

            query, key = main.Augmentation(moco_x,std_ratio=0.3)

            print('Sampling done')

            '#2 MoCo pre-train'
            model_q = main.Encoder_2().to(device)
            model_k = copy.deepcopy(model_q)

            main.MoCo_train(query, key, model_q, model_k, device, self.K,self.moco_batch_size,
                              self.moco_lr, self.moco_epochs, self.model_path, self.moco,
                              self.moco_save_loss, temp=0.07)  # self.model = model_name

            '#4 latent plot 저장'
            main.latent_(exper_num, Te_x, Te_y, model_q,self.model_path,  self.moco, self.plt_dir, self.fig)

            '#5 Oversampling - MJ_train 갯수만큼'
            G_z, G_y = main.latent_Oversamp_6(Enc, moco_x, moco_y, self.moco, 2500, 5)

            '#6 Tr_x,te_x의 latent z 구하기'
            tr_z = main.latent_tr(Tr_x,Enc,self.moco)
            te_z = main.latent_te(Te_x,Enc,self.moco)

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
            lincls = main.Latent_lincls_6().to(device)

            # CNN Train ~ eval 까지 한번에
            confusion, precision, recall, f1 = Cnn.train_eval(Train_loader, Test_loader, lincls, self.lincls_lr, self.lincls_ep)

            perform = [precision, recall, f1]

            Perform_Result.append(perform)
            Confusion_Result.append(confusion)

            total_end_time = time.time() - exper_start_time
            print('1회 실험 소요된 시간 ... : {:.2f}'.format(total_end_time))

            # presicison, recall, f1 저장
        pre_recall_f1_path = os.path.join(
            'C:\\Users\\com\\Desktop\\pytorch\\save_performance\\CWRU\\MoCo\\12k_DE\\pre_recall_f1',
            self.csv_name)
        confusion_path = os.path.join('C:\\Users\\com\\Desktop\\pytorch\\save_performance\\CWRU\\MoCo\\12k_DE\\confusion',
            self.csv_name)

        Perform_Result = np.array(Perform_Result)
        df_1 = pd.DataFrame(Perform_Result)
        df_1.to_csv(pre_recall_f1_path, index=False, header=False)

        # confusion matrix 저장
        Confusion_Result = np.array(Confusion_Result)
        Confusion_Result = Confusion_Result.reshape((-1, 6))
        df_2 = pd.DataFrame(Confusion_Result)
        df_2.to_csv(confusion_path, index=False, header=False)

'# 최종 활용'
class MoCo_CWRU_mi_7:
    def __init__(self, exper_num_, imbal_ratio, K,
                 moco_batch_size, moco_epochs, moco_lr,moco_save_loss,
                 lincls_ep,lincls_lr,csv_name):

        self.exper_num_ = exper_num_
        self.normal_path = 'D:\\Data\\CWRU\\not_normalize\\1024\\Overlap_N'
        self.de_path = 'D:\\Data\\CWRU\\not_normalize\\1024\\12k_FE_6'
        self.x = ['B7_x', 'I7_x', 'O7_x', 'B21_x', 'I21_x', 'O21_x']
        self.y = ['B7_y', 'I7_y', 'O7_y', 'B21_y', 'I21_y', 'O21_y']
        self.imbal_ratio = imbal_ratio
        self.split_ratio = 8
        self.K = K  # K = queue(dictionary) size
        self.moco_batch_size = moco_batch_size
        self.moco_epochs = moco_epochs
        self.moco_lr = moco_lr
        self.moco_save_loss = moco_save_loss
        self.model_path = 'C:\\Users\\com\\Desktop\\pytorch\\model\\save\\moco'  # model 상위 경로 / model은 한 폴더 전부 저장
        self.plt_dir = 'C:\\Users\\com\\Desktop\\pytorch\\plot\\moco'  # plot 상위 경로
        self.lincls_ep = lincls_ep
        self.lincls_lr = lincls_lr
        self.csv_name = csv_name


    def Run(self, model_name, fig_name):
        Perform_Result = []
        Confusion_Result = []

        for exper_num in range(self.exper_num_):
            self.moco = f'{model_name}_{exper_num + 1}.pth'  # model name
            self.fig = f'{fig_name}_{exper_num + 1}.png'     # figure name

            exper_start_time = time.time()

            print(f'{exper_num + 1}번째 {model_name} 실험 진행중입니다 ===========================================================')

            model_q = main.Encoder_2().to(device)
            model_k = copy.deepcopy(model_q)

            '#1 Sampling'
            moco_x, moco_y, Tr_x, Tr_y, Te_x, Te_y = main.Imbal_sampling_mi(self.normal_path, self.de_path, self.x, self.y,self.imbal_ratio, self.split_ratio)

            query, key = main.Augmentation(Tr_x,std_ratio=0.3)

            print('Sampling done')

            '#2 MoCo pre-train'
            main.MoCo_train(query, key, model_q, model_k, device, self.K,self.moco_batch_size,
                              self.moco_lr, self.moco_epochs, self.model_path, self.moco,
                              self.moco_save_loss, temp=0.07)  # self.model = model_name

            '#3 latent plot 저장'
            # moco.latent(exper_num, Te_x, Te_y, model_q,self.model_path,  self.moco, self.plt_dir, self.fig)

            '#4 Oversampling - MJ_train 갯수만큼'
            G_z, G_y = main.latent_Oversamp_7(model_q, moco_x, moco_y, self.moco, 2500, 5)

            '#5 Tr_x,te_x의 latent z 구하기'
            tr_z = main.Tr_z(Tr_x,model_q,self.moco)
            te_z = main.Te_z(Te_x,model_q,self.moco)

            # augmentation
            Sum_Train_z = np.concatenate((tr_z, G_z))
            Sum_Train_y = np.concatenate((Tr_y, G_y))

            '#6 Classification perform check'
            # Classification용 Data loader
            trainset = Cnn.Custom_data(Sum_Train_z, Sum_Train_y)
            Train_loader = DataLoader(trainset, batch_size=64, shuffle=True)

            testset = Cnn.Custom_data(te_z, Te_y)
            Test_loader = DataLoader(testset, batch_size=32, shuffle=True)

            # CNN 구조 불러오기
            lincls = main.Latent_lincls_7().to(device)

            # CNN Train ~ eval 까지 한번에
            confusion, precision, recall, f1 = Cnn.train_eval(Train_loader, Test_loader, lincls, self.lincls_lr, self.lincls_ep)

            perform = [precision, recall, f1]

            Perform_Result.append(perform)
            Confusion_Result.append(confusion)

            total_end_time = time.time() - exper_start_time
            print('1회 실험 소요된 시간 ... : {:.2f}'.format(total_end_time))

            # presicison, recall, f1 저장
        pre_recall_f1_path = os.path.join(
            'C:\\Users\\com\\Desktop\\pytorch\\save_performance\\CWRU\\MoCo\\12k_FE\\1024\\pre_recall_f1',
            self.csv_name)
        confusion_path = os.path.join('C:\\Users\\com\\Desktop\\pytorch\\save_performance\\CWRU\\MoCo\\12k_FE\\1024\\confusion',
            self.csv_name)

        Perform_Result = np.array(Perform_Result)
        df_1 = pd.DataFrame(Perform_Result)
        df_1.to_csv(pre_recall_f1_path, index=False, header=False)

        # confusion matrix 저장
        Confusion_Result = np.array(Confusion_Result)
        Confusion_Result = Confusion_Result.reshape((-1, 7))
        df_2 = pd.DataFrame(Confusion_Result)
        df_2.to_csv(confusion_path, index=False, header=False)

class MoCo_CWRU_mi_14:
    def __init__(self, exper_num_, imbal_ratio, K,
                 moco_batch_size, moco_epochs, moco_lr,moco_save_loss,
                 lincls_ep,lincls_lr,csv_name):

        self.exper_num_ = exper_num_
        self.normal_path = 'D:\\Data\\CWRU\\not_normalize\\1024\\N'
        self.de_path = 'D:\\Data\\CWRU\\not_normalize\\1024\\12k_FE_14'
        self.x = ['B21_x','B14_x','B7_x','I21_x','I14_x','I7_x','O21_3_x','O21_6_x',
                  'O14_3_x','O14_6_x','O7_3_x','O7_6_x','O7_12_x']
        self.y = ['B21_y','B14_y','B7_y','I21_y','I14_y','I7_y','O21_3_y','O21_6_y',
                  'O14_3_y','O14_6_y','O7_3_y','O7_6_y','O7_12_y']
        self.imbal_ratio = imbal_ratio
        self.split_ratio = 8
        self.K = K  # K = queue(dictionary) size
        self.moco_batch_size = moco_batch_size
        self.moco_epochs = moco_epochs
        self.moco_lr = moco_lr
        self.moco_save_loss = moco_save_loss
        self.model_path = 'C:\\Users\\com\\Desktop\\pytorch\\model\\save\\moco'  # model 상위 경로 / model은 한 폴더 전부 저장
        self.plt_dir = 'C:\\Users\\com\\Desktop\\pytorch\\plot\\moco'  # plot 상위 경로
        self.lincls_ep = lincls_ep
        self.lincls_lr = lincls_lr
        self.csv_name = csv_name


    def Run(self, model_name, fig_name):
        Perform_Result = []
        Confusion_Result = []

        Enc = main.Encoder_3().to(device)

        for exper_num in range(self.exper_num_):
            self.moco = f'{model_name}_{exper_num + 1}.pth'  # model name
            self.fig = f'{fig_name}_{exper_num + 1}.png'     # figure name

            exper_start_time = time.time()

            print(f'{exper_num + 1}번째 {model_name} 실험 진행중입니다 ===========================================================')

            '#1 Sampling'
            moco_x, moco_y, Tr_x, Tr_y, Te_x, Te_y = main.Imbal_sampling_2_mi(self.normal_path, self.de_path, self.x, self.y,self.imbal_ratio, self.split_ratio)

            query, key = main.Augmentation(moco_x,std_ratio=0.3)

            print('Sampling done')

            '#2 MoCo pre-train'
            model_q = main.Encoder_3().to(device)
            model_k = copy.deepcopy(model_q)

            main.MoCo_train(query, key, model_q, model_k, device, self.K,self.moco_batch_size,
                              self.moco_lr, self.moco_epochs, self.model_path, self.moco,
                              self.moco_save_loss, temp=0.07)  # self.model = model_name

            '#4 latent plot 저장'
            # moco.latent(exper_num, Te_x, Te_y, model_q,self.model_path,  self.moco, self.plt_dir, self.fig)

            '#5 Oversampling - MJ_train 갯수만큼'
            G_z, G_y = main.latent_Oversamp_14(Enc, moco_x, moco_y, self.moco, 1200, 5)

            '#6 Tr_x,te_x의 latent z 구하기'
            tr_z = main.latent_tr(Tr_x,Enc,self.moco)
            te_z = main.latent_te(Te_x,Enc,self.moco)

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
            lincls = main.Latent_lincls_14().to(device)

            # CNN Train ~ eval 까지 한번에
            confusion, precision, recall, f1 = Cnn.train_eval(Train_loader, Test_loader, lincls, self.lincls_lr, self.lincls_ep)

            perform = [precision, recall, f1]

            Perform_Result.append(perform)
            Confusion_Result.append(confusion)

            total_end_time = time.time() - exper_start_time
            print('1회 실험 소요된 시간 ... : {:.2f}'.format(total_end_time))

            # presicison, recall, f1 저장
        pre_recall_f1_path = os.path.join(
            'C:\\Users\\com\\Desktop\\pytorch\\save_performance\\CWRU\\MoCo\\12k_FE\\1024\\pre_recall_f1',
            self.csv_name)
        confusion_path = os.path.join('C:\\Users\\com\\Desktop\\pytorch\\save_performance\\CWRU\\MoCo\\12k_FE\\1024\\confusion',
            self.csv_name)

        Perform_Result = np.array(Perform_Result)
        df_1 = pd.DataFrame(Perform_Result)
        df_1.to_csv(pre_recall_f1_path, index=False, header=False)

        # confusion matrix 저장
        Confusion_Result = np.array(Confusion_Result)
        Confusion_Result = Confusion_Result.reshape((-1, 14))
        df_2 = pd.DataFrame(Confusion_Result)
        df_2.to_csv(confusion_path, index=False, header=False)

class MoCo_CWRU_mi_16:
    def __init__(self, exper_num_, imbal_ratio, K,
                 moco_batch_size, moco_epochs, moco_lr,moco_save_loss,
                 lincls_ep,lincls_lr,csv_name):

        self.exper_num_ = exper_num_
        self.normal_path = 'D:\\Data\\CWRU\\normalize\\1024\\Overlap_N'
        self.de_path = 'D:\\Data\\CWRU\\normalize\\1024\\12k_DE_16'
        self.x = ['B28_x','B21_x','B14_x','B7_x','I28_x','I21_x','I14_x','I7_x','O21_3_x','O21_6_x',
                     'O21_12_x','O14_6_x','O7_3_x','O7_6_x','O7_12_x']
        self.y = ['B28_y','B21_y','B14_y','B7_y','I28_y','I21_y','I14_y','I7_y','O21_3_y','O21_6_y',
                    'O21_12_y','O14_6_y','O7_3_y','O7_6_y','O7_12_y']
        self.imbal_ratio = imbal_ratio
        self.split_ratio = 8
        self.K = K  # K = queue(dictionary) size
        self.moco_batch_size = moco_batch_size
        self.moco_epochs = moco_epochs
        self.moco_lr = moco_lr
        self.moco_save_loss = moco_save_loss
        self.model_path = 'C:\\Users\\com\\Desktop\\pytorch\\model\\save\\moco'  # model 상위 경로 / model은 한 폴더 전부 저장
        self.plt_dir = 'C:\\Users\\com\\Desktop\\pytorch\\plot\\moco'  # plot 상위 경로
        self.lincls_ep = lincls_ep
        self.lincls_lr = lincls_lr
        self.csv_name = csv_name


    def Run(self, model_name, fig_name):
        Perform_Result = []
        Confusion_Result = []

        Enc = main.Encoder().to(device)

        for exper_num in range(self.exper_num_):
            self.moco = f'{model_name}_{exper_num + 1}.pth'  # model name
            self.fig = f'{fig_name}_{exper_num + 1}.png'     # figure name

            exper_start_time = time.time()

            print(f'{exper_num + 1}번째 MoCo 실험 진행중입니다 ===========================================================')

            '#1 Sampling'
            moco_x, moco_y, Tr_x, Tr_y, Te_x, Te_y = main.Imbal_sampling_mi(self.normal_path, self.de_path, self.x, self.y,self.imbal_ratio, self.split_ratio)

            query, key = main.Augmentation(moco_x,std_ratio=0.3)

            print('Sampling done')

            '#2 MoCo pre-train'
            model_q = main.Encoder().to(device)
            model_k = copy.deepcopy(model_q)

            main.MoCo_train(query, key, model_q, model_k, device, self.K,self.moco_batch_size,
                              self.moco_lr, self.moco_epochs, self.model_path, self.moco,
                              self.moco_save_loss, temp=0.07)  # self.model = model_name

            '#4 latent plot 저장'
            # moco.latent(exper_num, Te_x, Te_y, model_q,self.model_path,  self.moco, self.plt_dir, self.fig)

            '#5 Oversampling - MJ_train 갯수만큼'
            G_z, G_y = main.latent_Oversamp_16(Enc, moco_x, moco_y, self.moco, 5000, 5)

            '#6 Tr_x,te_x의 latent z 구하기'
            tr_z = main.latent_tr(Tr_x,Enc,self.moco)
            te_z = main.latent_te(Te_x,Enc,self.moco)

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
            lincls = main.Latent_lincls_16().to(device)

            # CNN Train ~ eval 까지 한번에
            confusion, precision, recall, f1 = Cnn.train_eval(Train_loader, Test_loader, lincls, self.lincls_lr, self.lincls_ep)

            perform = [precision, recall, f1]

            Perform_Result.append(perform)
            Confusion_Result.append(confusion)

            total_end_time = time.time() - exper_start_time
            print('1회 실험 소요된 시간 ... : {:.2f}'.format(total_end_time))

            # presicison, recall, f1 저장
        pre_recall_f1_path = os.path.join(
            'C:\\Users\\com\\Desktop\\pytorch\\save_performance\\CWRU\\MoCo\\12k_DE\\1024\\pre_recall_f1',
            self.csv_name)
        confusion_path = os.path.join(
            'C:\\Users\\com\\Desktop\\pytorch\\save_performance\\CWRU\\MoCo\\12k_DE\\1024\\confusion',
            self.csv_name)

        Perform_Result = np.array(Perform_Result)
        df_1 = pd.DataFrame(Perform_Result)
        df_1.to_csv(pre_recall_f1_path, index=False, header=False)

        # confusion matrix 저장
        Confusion_Result = np.array(Confusion_Result)
        Confusion_Result = Confusion_Result.reshape((-1, 16))
        df_2 = pd.DataFrame(Confusion_Result)
        df_2.to_csv(confusion_path, index=False, header=False)

class Long_MoCo_CWRU_mi_7:
    def __init__(self, exper_num_, imbal_ratio, K,
                 moco_batch_size, moco_epochs, moco_lr,moco_save_loss,
                 lincls_ep,lincls_lr,csv_name):

        self.exper_num_ = exper_num_
        self.normal_path = 'D:\\Data\\CWRU\\normalize\\10240\\Overlap_N_50'
        self.de_path = 'D:\\Data\\CWRU\\normalize\\10240\\12k_FE_6'
        self.x = ['B7_x', 'I7_x', 'O7_x', 'B21_x', 'I21_x', 'O21_x']
        self.y = ['B7_y', 'I7_y', 'O7_y', 'B21_y', 'I21_y', 'O21_y']
        self.imbal_ratio = imbal_ratio
        self.split_ratio = 8
        self.K = K  # K = queue(dictionary) size
        self.moco_batch_size = moco_batch_size
        self.moco_epochs = moco_epochs
        self.moco_lr = moco_lr
        self.moco_save_loss = moco_save_loss
        self.model_path = 'C:\\Users\\com\\Desktop\\pytorch\\model\\save\\moco'  # model 상위 경로 / model은 한 폴더 전부 저장
        self.plt_dir = 'C:\\Users\\com\\Desktop\\pytorch\\plot\\moco'  # plot 상위 경로
        self.lincls_ep = lincls_ep
        self.lincls_lr = lincls_lr
        self.csv_name = csv_name


    def Run(self, model_name, fig_name):
        Perform_Result = []
        Confusion_Result = []

        Enc = main.Long_Encoder().to(device)

        for exper_num in range(self.exper_num_):
            self.moco = f'{model_name}_{exper_num + 1}.pth'  # model name
            self.fig = f'{fig_name}_{exper_num + 1}.png'     # figure name

            exper_start_time = time.time()

            print(f'{exper_num + 1}번째 MoCo 실험 진행중입니다 ===========================================================')

            '#1 Sampling'
            moco_x, moco_y, Tr_x, Tr_y, Te_x, Te_y = main.Imbal_sampling_2_mi(self.normal_path, self.de_path, self.x, self.y,self.imbal_ratio, self.split_ratio)

            query, key = main.Augmentation(moco_x,std_ratio=0.3)

            print('Sampling done')

            '#2 MoCo pre-train'
            model_q = main.Long_Encoder().to(device)
            model_k = copy.deepcopy(model_q)

            main.Long_MoCo_train(query, key, model_q, model_k, device, self.K,self.moco_batch_size,
                              self.moco_lr, self.moco_epochs, self.model_path, self.moco,
                              self.moco_save_loss, temp=0.07)  # self.model = model_name

            '#4 latent plot 저장'
            # moco.latent(exper_num, Te_x, Te_y, model_q,self.model_path,  self.moco, self.plt_dir, self.fig)

            '#5 Oversampling - MJ_train 갯수만큼'
            G_z, G_y = main.latent_Oversamp_7(Enc, moco_x, moco_y, self.moco, 250, 5)

            '#6 Tr_x,te_x의 latent z 구하기'
            tr_z = main.latent_tr(Tr_x,Enc,self.moco)
            te_z = main.latent_te(Te_x,Enc,self.moco)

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
            lincls = main.Latent_lincls_7().to(device)

            # CNN Train ~ eval 까지 한번에
            confusion, precision, recall, f1 = Cnn.train_eval(Train_loader, Test_loader, lincls, self.lincls_lr, self.lincls_ep)

            perform = [precision, recall, f1]

            Perform_Result.append(perform)
            Confusion_Result.append(confusion)

            total_end_time = time.time() - exper_start_time
            print('1회 실험 소요된 시간 ... : {:.2f}'.format(total_end_time))

            # presicison, recall, f1 저장
        pre_recall_f1_path = os.path.join(
            'C:\\Users\\com\\Desktop\\pytorch\\save_performance\\CWRU\\MoCo\\12k_FE\\pre_recall_f1',
            self.csv_name)
        confusion_path = os.path.join('C:\\Users\\com\\Desktop\\pytorch\\save_performance\\CWRU\\MoCo\\12k_FE\\confusion',
            self.csv_name)

        Perform_Result = np.array(Perform_Result)
        df_1 = pd.DataFrame(Perform_Result)
        df_1.to_csv(pre_recall_f1_path, index=False, header=False)

        # confusion matrix 저장
        Confusion_Result = np.array(Confusion_Result)
        Confusion_Result = Confusion_Result.reshape((-1, 7))
        df_2 = pd.DataFrame(Confusion_Result)
        df_2.to_csv(confusion_path, index=False, header=False)

class Medium_MoCo_CWRU_mi_7:
    def __init__(self, exper_num_, imbal_ratio, K,
                 moco_batch_size, moco_epochs, moco_lr,moco_save_loss,
                 lincls_ep,lincls_lr,csv_name):

        self.exper_num_ = exper_num_
        self.normal_path = 'D:\\Data\\CWRU\\normalize\\5120\\Overlap_N_75'
        self.de_path = 'D:\\Data\\CWRU\\normalize\\5120\\12k_FE_6'
        self.x = ['B7_x', 'I7_x', 'O7_x', 'B21_x', 'I21_x', 'O21_x']
        self.y = ['B7_y', 'I7_y', 'O7_y', 'B21_y', 'I21_y', 'O21_y']
        self.imbal_ratio = imbal_ratio
        self.split_ratio = 8
        self.K = K  # K = queue(dictionary) size
        self.moco_batch_size = moco_batch_size
        self.moco_epochs = moco_epochs
        self.moco_lr = moco_lr
        self.moco_save_loss = moco_save_loss
        self.model_path = 'C:\\Users\\com\\Desktop\\pytorch\\model\\save\\moco'  # model 상위 경로 / model은 한 폴더 전부 저장
        self.plt_dir = 'C:\\Users\\com\\Desktop\\pytorch\\plot\\moco'  # plot 상위 경로
        self.lincls_ep = lincls_ep
        self.lincls_lr = lincls_lr
        self.csv_name = csv_name


    def Run(self, model_name, fig_name):
        Perform_Result = []
        Confusion_Result = []

        Enc = main.Medium_Encoder().to(device)

        for exper_num in range(self.exper_num_):
            self.moco = f'{model_name}_{exper_num + 1}.pth'  # model name
            self.fig = f'{fig_name}_{exper_num + 1}.png'     # figure name

            exper_start_time = time.time()

            print(f'{exper_num + 1}번째 {model_name} 실험 진행중입니다 ===========================================================')

            '#1 Sampling'
            moco_x, moco_y, Tr_x, Tr_y, Te_x, Te_y = main.Imbal_sampling_mi(self.normal_path, self.de_path, self.x, self.y,self.imbal_ratio, self.split_ratio)
            query, key = main.Augmentation(moco_x,std_ratio=0.5)

            print('Sampling done')

            '#2 MoCo pre-train'
            model_q = main.Medium_Encoder().to(device)
            model_k = copy.deepcopy(model_q)

            main.Medidum_MoCo_train(query, key, model_q, model_k, device, self.K,self.moco_batch_size,
                              self.moco_lr, self.moco_epochs, self.model_path, self.moco,
                              self.moco_save_loss, temp=0.07)  # self.model = model_name

            '#4 latent plot 저장'
            # moco.latent(exper_num, Te_x, Te_y, model_q,self.model_path,  self.moco, self.plt_dir, self.fig)

            '#5 Oversampling - MJ_train 갯수만큼'
            G_z, G_y = main.latent_Oversamp_7(Enc, Tr_x, Tr_y, self.moco, 1000, 5)

            '#6 Tr_x,te_x의 latent z 구하기'
            tr_z = main.latent_tr(Tr_x,Enc,self.moco)
            te_z = main.latent_te(Te_x,Enc,self.moco)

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
            lincls = main.Latent_lincls_7().to(device)

            # CNN Train ~ eval 까지 한번에
            confusion, precision, recall, f1 = Cnn.train_eval(Train_loader, Test_loader, lincls, self.lincls_lr, self.lincls_ep)

            perform = [precision, recall, f1]

            Perform_Result.append(perform)
            Confusion_Result.append(confusion)

            total_end_time = time.time() - exper_start_time
            print('1회 실험 소요된 시간 ... : {:.2f}'.format(total_end_time))

            # presicison, recall, f1 저장
        pre_recall_f1_path = os.path.join(
            'C:\\Users\\com\\Desktop\\pytorch\\save_performance\\CWRU\\MoCo\\12k_FE\\5120\\pre_recall_f1',
            self.csv_name)
        confusion_path = os.path.join('C:\\Users\\com\\Desktop\\pytorch\\save_performance\\CWRU\\MoCo\\12k_FE\\5120\\confusion',
            self.csv_name)

        Perform_Result = np.array(Perform_Result)
        df_1 = pd.DataFrame(Perform_Result)
        df_1.to_csv(pre_recall_f1_path, index=False, header=False)

        # confusion matrix 저장
        Confusion_Result = np.array(Confusion_Result)
        Confusion_Result = Confusion_Result.reshape((-1, 7))
        df_2 = pd.DataFrame(Confusion_Result)
        df_2.to_csv(confusion_path, index=False, header=False)

class Long_MoCo_CWRU_mi_16:
    def __init__(self, exper_num_, imbal_ratio, K,
                 moco_batch_size, moco_epochs, moco_lr,moco_save_loss,
                 lincls_ep,lincls_lr,csv_name):

        self.exper_num_ = exper_num_
        self.normal_path = 'D:\\Data\\CWRU\\normalize\\10240\\Overlap_N'
        self.de_path = 'D:\\Data\\CWRU\\normalize\\10240\\12k_DE_16'
        self.x = ['B28_x','B21_x','B14_x','B7_x','I28_x','I21_x','I14_x','I7_x','O21_3_x','O21_6_x',
                     'O21_12_x','O14_6_x','O7_3_x','O7_6_x','O7_12_x']
        self.y = ['B28_y','B21_y','B14_y','B7_y','I28_y','I21_y','I14_y','I7_y','O21_3_y','O21_6_y',
                    'O21_12_y','O14_6_y','O7_3_y','O7_6_y','O7_12_y']
        self.imbal_ratio = imbal_ratio
        self.split_ratio = 8
        self.K = K  # K = queue(dictionary) size
        self.moco_batch_size = moco_batch_size
        self.moco_epochs = moco_epochs
        self.moco_lr = moco_lr
        self.moco_save_loss = moco_save_loss
        self.model_path = 'C:\\Users\\com\\Desktop\\pytorch\\model\\save\\moco'  # model 상위 경로 / model은 한 폴더 전부 저장
        self.plt_dir = 'C:\\Users\\com\\Desktop\\pytorch\\plot\\moco'  # plot 상위 경로
        self.lincls_ep = lincls_ep
        self.lincls_lr = lincls_lr
        self.csv_name = csv_name


    def Run(self, model_name, fig_name):
        Perform_Result = []
        Confusion_Result = []

        Enc = main.Long_Encoder().to(device)

        for exper_num in range(self.exper_num_):
            self.moco = f'{model_name}_{exper_num + 1}.pth'  # model name
            self.fig = f'{fig_name}_{exper_num + 1}.png'     # figure name

            exper_start_time = time.time()

            print(f'{exper_num + 1}번째 MoCo 실험 진행중입니다 ===========================================================')

            '#1 Sampling'
            moco_x, moco_y, Tr_x, Tr_y, Te_x, Te_y = main.Imbal_sampling_mi(self.normal_path, self.de_path, self.x, self.y,self.imbal_ratio, self.split_ratio)

            query, key = main.Augmentation(moco_x,std_ratio=0.3)

            print('Sampling done')

            '#2 MoCo pre-train'
            model_q = main.Long_Encoder().to(device)
            model_k = copy.deepcopy(model_q)

            main.Long_MoCo_train(query, key, model_q, model_k, device, self.K,self.moco_batch_size,
                              self.moco_lr, self.moco_epochs, self.model_path, self.moco,
                              self.moco_save_loss, temp=0.07)  # self.model = model_name

            '#4 latent plot 저장'
            # moco.latent(exper_num, Te_x, Te_y, model_q,self.model_path,  self.moco, self.plt_dir, self.fig)

            '#5 Oversampling - MJ_train 갯수만큼'
            G_z, G_y = main.latent_Oversamp_16(Enc, moco_x, moco_y, self.moco, 500, 5)

            '#6 Tr_x,te_x의 latent z 구하기'
            tr_z = main.latent_tr(Tr_x,Enc,self.moco)
            te_z = main.latent_te(Te_x,Enc,self.moco)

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
            lincls = main.Latent_lincls_16().to(device)

            # CNN Train ~ eval 까지 한번에
            confusion, precision, recall, f1 = Cnn.train_eval(Train_loader, Test_loader, lincls, self.lincls_lr, self.lincls_ep)

            perform = [precision, recall, f1]

            Perform_Result.append(perform)
            Confusion_Result.append(confusion)

            total_end_time = time.time() - exper_start_time
            print('1회 실험 소요된 시간 ... : {:.2f}'.format(total_end_time))

            # presicison, recall, f1 저장
        pre_recall_f1_path = os.path.join(
            'C:\\Users\\com\\Desktop\\pytorch\\save_performance\\CWRU\\MoCo\\12k_DE\\pre_recall_f1',
            self.csv_name)
        confusion_path = os.path.join('C:\\Users\\com\\Desktop\\pytorch\\save_performance\\CWRU\\MoCo\\12k_DE\\confusion',
            self.csv_name)

        Perform_Result = np.array(Perform_Result)
        df_1 = pd.DataFrame(Perform_Result)
        df_1.to_csv(pre_recall_f1_path, index=False, header=False)

        # confusion matrix 저장
        Confusion_Result = np.array(Confusion_Result)
        Confusion_Result = Confusion_Result.reshape((-1, 16))
        df_2 = pd.DataFrame(Confusion_Result)
        df_2.to_csv(confusion_path, index=False, header=False)

class Long_MoCo_CWRU_mi_14:
    def __init__(self, exper_num_, imbal_ratio, K,
                 moco_batch_size, moco_epochs, moco_lr,moco_save_loss,
                 lincls_ep,lincls_lr,csv_name):

        self.exper_num_ = exper_num_
        self.normal_path = 'D:\\Data\\CWRU\\not_normalize\\10240\\Overlap_N'
        self.de_path = 'D:\\Data\\CWRU\\not_normalize\\10240\\12k_FE_14'
        self.x = ['B21_x','B14_x','B7_x','I21_x','I14_x','I7_x','O21_3_x','O21_6_x',
                  'O14_3_x','O14_6_x','O7_3_x','O7_6_x','O7_12_x']
        self.y = ['B21_y','B14_y','B7_y','I21_y','I14_y','I7_y','O21_3_y','O21_6_y',
                  'O14_3_y','O14_6_y','O7_3_y','O7_6_y','O7_12_y']
        self.imbal_ratio = imbal_ratio
        self.split_ratio = 8
        self.K = K  # K = queue(dictionary) size
        self.moco_batch_size = moco_batch_size
        self.moco_epochs = moco_epochs
        self.moco_lr = moco_lr
        self.moco_save_loss = moco_save_loss
        self.model_path = 'C:\\Users\\com\\Desktop\\pytorch\\model\\save\\moco'  # model 상위 경로 / model은 한 폴더 전부 저장
        self.plt_dir = 'C:\\Users\\com\\Desktop\\pytorch\\plot\\moco'  # plot 상위 경로
        self.lincls_ep = lincls_ep
        self.lincls_lr = lincls_lr
        self.csv_name = csv_name


    def Run(self, model_name, fig_name):
        Perform_Result = []
        Confusion_Result = []

        Enc = main.Long_Encoder().to(device)

        for exper_num in range(self.exper_num_):
            self.moco = f'{model_name}_{exper_num + 1}.pth'  # model name
            self.fig = f'{fig_name}_{exper_num + 1}.png'     # figure name

            exper_start_time = time.time()

            print(f'{exper_num + 1}번째 {model_name} 실험 진행중입니다 ===========================================================')

            '#1 Sampling'
            moco_x, moco_y, Tr_x, Tr_y, Te_x, Te_y = main.Imbal_sampling_2_mi(self.normal_path, self.de_path, self.x, self.y,self.imbal_ratio, self.split_ratio)

            query, key = main.Augmentation(moco_x,std_ratio=0.3)

            print('Sampling done')

            '#2 MoCo pre-train'
            model_q = main.Long_Encoder().to(device)
            model_k = copy.deepcopy(model_q)

            main.Long_MoCo_train(query, key, model_q, model_k, device, self.K,self.moco_batch_size,
                              self.moco_lr, self.moco_epochs, self.model_path, self.moco,
                              self.moco_save_loss, temp=0.07)  # self.model = model_name

            '#3 latent plot 저장'
            # moco.latent(exper_num, Te_x, Te_y, model_q,self.model_path,  self.moco, self.plt_dir, self.fig)

            '#4 Oversampling - MJ_train 갯수만큼'
            G_z, G_y = main.latent_Oversamp_14(Enc, moco_x, moco_y, self.moco, 500, 5)

            '#5 Tr_x,te_x의 latent z 구하기'
            tr_z = main.latent_tr(Tr_x,Enc,self.moco)
            te_z = main.latent_te(Te_x,Enc,self.moco)

            # augmentation
            Sum_Train_z = np.concatenate((tr_z, G_z))
            Sum_Train_y = np.concatenate((Tr_y, G_y))

            '#6 Classification perform check'
            # Classification용 Data loader
            trainset = Cnn.Custom_data(Sum_Train_z, Sum_Train_y)
            Train_loader = DataLoader(trainset, batch_size=32, shuffle=True)

            testset = Cnn.Custom_data(te_z, Te_y)
            Test_loader = DataLoader(testset, batch_size=32, shuffle=True)

            # CNN 구조 불러오기
            lincls = main.Latent_lincls_16().to(device)

            # CNN Train ~ eval 까지 한번에
            confusion, precision, recall, f1 = Cnn.train_eval(Train_loader, Test_loader, lincls, self.lincls_lr, self.lincls_ep)

            perform = [precision, recall, f1]

            Perform_Result.append(perform)
            Confusion_Result.append(confusion)

            total_end_time = time.time() - exper_start_time
            print('1회 실험 소요된 시간 ... : {:.2f}'.format(total_end_time))

            # presicison, recall, f1 저장
        pre_recall_f1_path = os.path.join(
            'C:\\Users\\com\\Desktop\\pytorch\\save_performance\\CWRU\\MoCo\\12k_FE\\10240\\pre_recall_f1',
            self.csv_name)
        confusion_path = os.path.join('C:\\Users\\com\\Desktop\\pytorch\\save_performance\\CWRU\\MoCo\\12k_FE\\10240\\confusion',
            self.csv_name)

        Perform_Result = np.array(Perform_Result)
        df_1 = pd.DataFrame(Perform_Result)
        df_1.to_csv(pre_recall_f1_path, index=False, header=False)

        # confusion matrix 저장
        Confusion_Result = np.array(Confusion_Result)
        Confusion_Result = Confusion_Result.reshape((-1, 14))
        df_2 = pd.DataFrame(Confusion_Result)
        df_2.to_csv(confusion_path, index=False, header=False)

'#moco만 mi로만 train 후 latent에서 oversamp'
class MoCo_mi_z_oversamp:
    def __init__(self, exper_num_, mj_num, s_mi_num, w_mi_num, K,
                 moco_batch_size, moco_epochs, moco_lr,moco_save_loss,
                 lincls_epochs ,csv_name):

        self.exper_num_ = exper_num_                                            # exper_num_ = 전체 실험 횟수
        self.mj_num = mj_num
        self.s_mi_num = s_mi_num
        self.w_mi_num = w_mi_num
        self.K = K                                                              # K = queue(dictionary) size
        self.moco_batch_size = moco_batch_size
        self.moco_epochs = moco_epochs
        self.moco_lr = moco_lr
        self.moco_save_loss = moco_save_loss
        self.model_path = 'C:\\Users\\com\\Desktop\\pytorch\\model\\save\\moco'  # model 상위 경로 / model은 한 폴더 전부 저장
        self.plt_dir = 'C:\\Users\\com\\Desktop\\pytorch\\plot\\moco'           # plot 상위 경로
        self.lincls_epochs = lincls_epochs
        self.csv_name = csv_name
        # self.tr_model = model.tr_model().to(device)

    def Run(self, model_name, fig_name):
        Perform_Result = []
        Confusion_Result = []

        Enc = model.Encoder().to(device)

        for exper_num in range(self.exper_num_):
            self.moco = f'{model_name}_{exper_num + 1}.pth'  # model name
            self.fig = f'{fig_name}_{exper_num + 1}.png'     # figure name

            exper_start_time = time.time()

            print(f'{exper_num + 1}번째 {model_name} 실험 진행중입니다 ===========================================================')

            '#1 Sampling'
            moco_x, moco_y ,Tr_x, Tr_y, Te_x, Te_y = moco.Data_load_2(self.mj_num, self.s_mi_num, self.w_mi_num)
            query, key = moco.Augmentation(moco_x[0], moco_x[1], moco_x[2],std_ratio=0.3)

            # query, key = moco.Augmentation_shuffle_2(moco_x,std_ratio_1=0.4, std_ratio_2=0.2)
            # query, key = moco.Aug_smote(Tr_x,Tr_y)

            print('Sampling done')

            '#2 MoCo pre-train'
            model_q = model.Encoder().to(device)
            model_k = copy.deepcopy(model_q)

            moco.MoCo_train(query, key, model_q, model_k, device, self.K, self.moco_batch_size,
                              self.moco_lr, self.moco_epochs, self.model_path, self.moco,
                              self.moco_save_loss, temp=0.07)  # self.model = model_name

            '#3 Latent plot 저장'
            moco.latent(exper_num, Te_x, Te_y, model_q, self.model_path, self.moco, self.plt_dir, self.fig)

            '#4 Oversampling - MJ_train 갯수만큼'
            G_z1, G_y1 = moco.latent_Oversamp(Enc, moco_x, moco_y, self.moco, 900, 5)
            G_z2, G_y2 = moco.latent_Oversamp(Enc, moco_x, moco_y, self.moco, 800, 5)
            G_z3, G_y3 = moco.latent_Oversamp(Enc, moco_x, moco_y, self.moco, 800, 5)
            G_z4, G_y4 = moco.latent_Oversamp(Enc, moco_x, moco_y, self.moco, 800, 5)
            # G_z5, G_y5 = moco.latent_Oversamp(Enc, moco_x, moco_y, self.moco, 900, 5)
            # G_z6, G_y6 = moco.latent_Oversamp(Enc, moco_x, moco_y, self.moco, 800, 5)
            # G_z7, G_y7 = moco.latent_Oversamp(Enc, moco_x, moco_y, self.moco, 800, 5)
            # G_z8, G_y8 = moco.latent_Oversamp(Enc, moco_x, moco_y, self.moco, 800, 5)

            G_z = np.concatenate((G_z1, G_z2, G_z3, G_z4))
            G_y = np.concatenate((G_y1, G_y2, G_y3, G_y4))

            # moco.latent(exper_num, Te_x, Te_y, model_q, self.model_path, self.moco, self.plt_dir, self.fig)

            # G_z = np.concatenate((G_z1, G_z2, G_z3, G_z4,G_z5, G_z6, G_z7, G_z8))
            # G_y = np.concatenate((G_y1, G_y2, G_y3, G_y4,G_y5, G_y6, G_y7, G_y8))

            '#5 Tr_x,te_x의 latent z 구하기'
            tr_z = moco.latent_tr_2(Tr_x,Enc,self.moco)
            te_z = moco.latent_te(Te_x,Enc,self.moco)

            # augmentation
            Sum_Train_z = np.concatenate((tr_z, G_z))
            Sum_Train_y = np.concatenate((Tr_y[0], Tr_y[1], Tr_y[2], G_y))

            '#6 Classification perform check'
            # Classification용 Data loader
            trainset = Cnn.Custom_data(Sum_Train_z, Sum_Train_y)
            Train_loader = DataLoader(trainset, batch_size=32, shuffle=True)  # 기존 batch 64

            testset = Cnn.Custom_data(te_z, Te_y)
            Test_loader = DataLoader(testset, batch_size=16, shuffle=True)   # 기존 batch 32

            # lincls(분류모델) 불러오기
            lincls = model.Latent_lincls().to(device)

            # CNN Train ~ eval 까지 한번에
            confusion, precision, recall, f1 = Cnn.train_eval(Train_loader, Test_loader, lincls, 1e-4, self.lincls_epochs)

            perform = [precision, recall, f1]

            Perform_Result.append(perform)
            Confusion_Result.append(confusion)

            total_end_time = time.time() - exper_start_time
            print('1회 실험 소요된 시간 ... : {:.2f}'.format(total_end_time))

            # presicison, recall, f1 저장
        pre_recall_f1_path = os.path.join('C:\\Users\\com\\Desktop\\pytorch\\save_performance\\MoCo\\pre_recall_f1',
                                            self.csv_name)
        confusion_path = os.path.join('C:\\Users\\com\\Desktop\\pytorch\\save_performance\\MoCo\\confusion',
                                      self.csv_name)

        Perform_Result = np.array(Perform_Result)
        df_1 = pd.DataFrame(Perform_Result)
        df_1.to_csv(pre_recall_f1_path, index=False, header=False)

        # confusion matrix 저장
        Confusion_Result = np.array(Confusion_Result)
        Confusion_Result = Confusion_Result.reshape((-1, 7))
        df_2 = pd.DataFrame(Confusion_Result)
        df_2.to_csv(confusion_path, index=False, header=False)



