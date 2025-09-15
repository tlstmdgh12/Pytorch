'#정리전 main py'

import torch
import MoCo.Simulator.models as model
import MoCo.Simulator.Previous.main_moco as moco
import time
import os
import copy
import warnings
import model.structure.CNN as Cnn
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix,f1_score
from sklearn import svm

torch.cuda.empty_cache() #gpu 캐시 데이터 삭제 - gpu out-of-memory 해결

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
warnings.filterwarnings(action='ignore') #userwarning 감추기

'# latent plot만 확인용'
class MoCo_latent:
    def __init__(self, exper_num_, mj_num, s_mi_num, w_mi_num, K,
                 moco_batch_size, moco_epochs, moco_lr,moco_loss):
        self.exper_num_ = exper_num_  # 전체 실험 횟수
        self.mj_num = mj_num
        self.s_mi_num = s_mi_num
        self.w_mi_num = w_mi_num
        self.K = K  # K = queue(dictionary) size
        self.moco_batch_size = moco_batch_size
        self.moco_epochs = moco_epochs
        self.moco_lr = moco_lr
        self.moco_loss = moco_loss
        self.model_path = '/model/save/moco'  # model 상위 경로 / model은 한 폴더 전부 저장
        self.plt_dir = '/plot/moco'  # plot 상위 경로

    def Run(self, model_name, fig_name):
        Perform_Result = []
        Confusion_Result = []

        Enc = model.Encoder().to(device)
        Dec = model.Decoder().to(device)

        for exper_num in range(self.exper_num_):
            self.moco = f'{model_name}_{exper_num + 1}.pth'  # model name
            self.fig = f'{fig_name}_{exper_num + 1}.png'     # figure name

            exper_start_time = time.time()

            print(f'{exper_num + 1}번째 MoCo 실험 진행중입니다 ===========================================================')

            '#1 Sampling'
            Tr_x, Tr_y, Te_x, Te_y = moco.Data_load(self.mj_num, self.s_mi_num, self.w_mi_num)
            query, key = moco.Augmentation(Tr_x[0], Tr_x[1], Tr_x[2],std_ratio=0.2)
            # query, key = moco.Aug_smote(Tr_x, Tr_y)

            print('Sampling done')

            '#2 MoCo pre-train'
            model_q = model.Encoder().to(device)
            model_k = copy.deepcopy(model_q)

            moco.MoCo_train_2(query, key, model_q, model_k, device, self.K,self.moco_batch_size,
                              self.moco_lr, self.moco_epochs, self.model_path, self.moco,
                              self.moco_loss,temp=0.07)  # self.model = model_name

            '#4 latent plot 저장'
            data,target = moco.latent_2(exper_num, Te_x, Te_y, self.model_path,  self.moco, self.plt_dir, self.fig)


        total_end_time = time.time() - exper_start_time
        print('1회 실험 소요된 시간 ... : {:.2f}'.format(total_end_time))
class MoCo_AE_latent:
    def __init__(self, exper_num_, mj_num, s_mi_num, w_mi_num, K,
                 moco_batch_size, moco_epochs, moco_lr):
        self.exper_num_ = exper_num_  # 전체 실험 횟수
        self.mj_num = mj_num
        self.s_mi_num = s_mi_num
        self.w_mi_num = w_mi_num
        self.K = K  # K = queue(dictionary) size
        self.moco_batch_size = moco_batch_size
        self.moco_epochs = moco_epochs
        self.moco_lr = moco_lr
        self.model_path = '/model/save/moco'  # model 상위 경로 / model은 한 폴더 전부 저장
        self.plt_dir = '/plot/moco'  # plot 상위 경로

    def Run(self, model_name, fig_name):
        Perform_Result = []
        Confusion_Result = []

        Enc = model.Encoder().to(device)
        Dec = model.Decoder().to(device)

        for exper_num in range(self.exper_num_):
            moco_name = f'moco_{exper_num + 1}.pth'
            dec_name = f'dec_{exper_num + 1}.pth'
            self.moco = f'{model_name}_{exper_num + 1}.pth'  # model name
            self.fig = f'{fig_name}_{exper_num + 1}.png'     # figure name

            exper_start_time = time.time()

            print(f'{exper_num + 1}번째 MoCo_AE 실험 진행중입니다 ===========================================================')

            '#1 Sampling'
            Tr_x, Tr_y, Te_x, Te_y = moco.Data_load(self.mj_num, self.s_mi_num, self.w_mi_num)
            query, key = moco.Augmentation(Tr_x[0], Tr_x[1], Tr_x[2],std_ratio=0.2)
            # query, key = moco.Aug_smote(Tr_x, Tr_y)

            print('Sampling done')

            '#2 MoCo pre-train'
            model_q = model.Encoder().to(device)
            model_k = copy.deepcopy(model_q)

            moco.MoCo_AE(query, key, model_q, model_k, Dec, device, self.K, self.moco_batch_size,
                         self.moco_lr, self.moco_epochs, self.model_path, moco_name, dec_name)

            moco.latent(exper_num, Te_x, Te_y, self.model_path, moco_name, self.plt_dir, self.fig)

        total_end_time = time.time() - exper_start_time
        print('1회 실험 소요된 시간 ... : {:.2f}'.format(total_end_time))

'#DeepSMOTE train 후 oversamp'
class Deep_oversamp:
    def __init__(self, exper_num_, mj_num, s_mi_num, w_mi_num,
                 deep_batch_size, deep_epochs, deep_lr,
                 cnn_epochs, csv_name):

        self.exper_num_ = exper_num_  # 전체 실험 횟수
        self.mj_num = mj_num
        self.s_mi_num = s_mi_num
        self.w_mi_num = w_mi_num
        self.deep_batch_size = deep_batch_size
        self.deep_epochs = deep_epochs
        self.deep_lr = deep_lr
        self.model_path = '/model/save/moco'  # model 상위 경로 / model은 한 폴더 전부 저장
        self.plt_dir = '/plot/moco'  # plot 상위 경로
        self.cnn_epochs = cnn_epochs
        self.csv_name = csv_name

    def Run(self, fig_name):
        Perform_Result = []
        Confusion_Result = []

        Enc = model.Encoder().to(device)
        Dec = model.Decoder().to(device)

        for exper_num in range(self.exper_num_):
            self.fig = f'{fig_name}_{exper_num + 1}.png'  # figure name

            exper_start_time = time.time()

            print(f'{exper_num + 1}번째 {fig_name} 실험 진행중입니다 ===========================================================')

            '#1 Sampling'
            Tr_x, Tr_y, Te_x, Te_y = moco.Data_load(self.mj_num, self.s_mi_num, self.w_mi_num)

            '#2 DeepSMOTE pre-train'
            moco.Deep_train(Tr_x, Tr_y, Enc, Dec, self.deep_lr, self.deep_epochs, self.deep_batch_size, self.model_path)

            '#3 latent plot 저장'
            moco.latent(exper_num, Te_x, Te_y, Enc, self.model_path,f'enc_{self.deep_epochs}.pth', self.plt_dir, self.fig)

            '#4 Oversampling - MJ_train 갯수만큼'
            G_x1, G_y1 = moco.Oversamp(Enc, Dec, Tr_x, Tr_y, f'enc_{self.deep_epochs}.pth',
                                       f'dec_{self.deep_epochs}.pth', 900, 5)
            G_x2, G_y2 = moco.Oversamp(Enc, Dec, Tr_x, Tr_y, f'enc_{self.deep_epochs}.pth',
                                       f'dec_{self.deep_epochs}.pth', 800, 5)
            G_x3, G_y3 = moco.Oversamp(Enc, Dec, Tr_x, Tr_y, f'enc_{self.deep_epochs}.pth',
                                       f'dec_{self.deep_epochs}.pth', 800, 5)
            G_x4, G_y4 = moco.Oversamp(Enc, Dec, Tr_x, Tr_y, f'enc_{self.deep_epochs}.pth',
                                       f'dec_{self.deep_epochs}.pth', 800, 5)

            G_x = np.concatenate((G_x1, G_x2, G_x3, G_x4))
            G_y = np.concatenate((G_y1, G_y2, G_y3, G_y4))

            # augmentation
            Sum_Train_x = np.concatenate((Tr_x[0], Tr_x[1], Tr_x[2], G_x))
            Sum_Train_y = np.concatenate((Tr_y[0], Tr_y[1], Tr_y[2], G_y))

            '#5 Classification perform check'
            # Classification용 Data loader
            train_loader, test_loader = Cnn.OneD_Data_loader(Sum_Train_x, Sum_Train_y, Te_x, Te_y, 64, 32, 1)

            # CNN 구조 불러오기
            cnn = Cnn.OneD_CNN_first().to(device)

            # CNN Train ~ eval 까지 한번에
            confusion, precision, recall, f1 = Cnn.train_eval(train_loader, test_loader, cnn, 1e-4, self.cnn_epochs)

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

'#DeepSMOTE train 후 latent space에서 classification 진행 '
class Deep_z_oversamp:
    def __init__(self, exper_num_, mj_num, s_mi_num, w_mi_num,
                 deep_batch_size, deep_epochs, deep_lr,
                 cnn_epochs, csv_name):

        self.exper_num_ = exper_num_  # 전체 실험 횟수
        self.mj_num = mj_num
        self.s_mi_num = s_mi_num
        self.w_mi_num = w_mi_num
        self.deep_batch_size = deep_batch_size
        self.deep_epochs = deep_epochs
        self.deep_lr = deep_lr
        self.model_path = '/model/save/moco'  # model 상위 경로 / model은 한 폴더 전부 저장
        self.plt_dir = '/plot/moco'  # plot 상위 경로
        self.cnn_epochs = cnn_epochs
        self.csv_name = csv_name

    def Run(self, fig_name):
        Perform_Result = []
        Confusion_Result = []

        Enc = model.Encoder().to(device)
        Dec = model.Decoder().to(device)

        for exper_num in range(self.exper_num_):
            self.fig = f'{fig_name}_{exper_num + 1}.png'  # figure name

            exper_start_time = time.time()

            print(f'{exper_num + 1}번째 {fig_name} 실험 진행중입니다 ===========================================================')

            '#1 Sampling'
            Tr_x, Tr_y, Te_x, Te_y = moco.Data_load(self.mj_num, self.s_mi_num, self.w_mi_num)

            moco.Deep_train(Tr_x, Tr_y, Enc, Dec, self.deep_lr, self.deep_epochs, self.deep_batch_size, self.model_path)

            '#4 latent plot 저장'
            moco.latent(exper_num, Te_x, Te_y, Enc,self.model_path, f'enc_{self.deep_epochs}.pth', self.plt_dir, self.fig)

            '#5 Oversampling - MJ_train 갯수만큼'
            G_z1, G_y1 = moco.latent_Oversamp(Enc, Tr_x, Tr_y, f'enc_{self.deep_epochs}.pth', 825, 5)
            G_z2, G_y2 = moco.latent_Oversamp(Enc, Tr_x, Tr_y, f'enc_{self.deep_epochs}.pth', 825, 5)
            G_z3, G_y3 = moco.latent_Oversamp(Enc, Tr_x, Tr_y, f'enc_{self.deep_epochs}.pth', 825, 5)
            G_z4, G_y4 = moco.latent_Oversamp(Enc, Tr_x, Tr_y, f'enc_{self.deep_epochs}.pth', 825, 5)

            G_z = np.concatenate((G_z1, G_z2, G_z3, G_z4))
            G_y = np.concatenate((G_y1, G_y2, G_y3, G_y4))

            # augmentation
            tr_z = moco.latent_tr_2(Tr_x, Enc, f'enc_{self.deep_epochs}.pth')
            te_z = moco.latent_te(Te_x, Enc,  f'enc_{self.deep_epochs}.pth')

            '#6 Classification perform check'
            Sum_Train_z = np.concatenate((tr_z, G_z))
            Sum_Train_y = np.concatenate((Tr_y[0], Tr_y[1], Tr_y[2], G_y))

            '#7 Classification perform check'
            # Classification용 Data loader
            trainset = Cnn.Custom_data(Sum_Train_z, Sum_Train_y)
            Train_loader = DataLoader(trainset, batch_size=64, shuffle=True)

            testset = Cnn.Custom_data(te_z, Te_y)
            Test_loader = DataLoader(testset, batch_size=32, shuffle=True)

            # CNN 구조 불러오기
            lincls = model.Latent_lincls().to(device)

            # CNN Train ~ eval 까지 한번에
            confusion, precision, recall, f1 = Cnn.train_eval(Train_loader, Test_loader, lincls, 1e-4, self.cnn_epochs)

            perform = [precision, recall, f1]

            Perform_Result.append(perform)
            Confusion_Result.append(confusion)

            exper_end_time = time.time()- exper_start_time
            print('1회 실험 소요된 시간 ... : {:.2f}'.format(exper_end_time))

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

'# moco만 mi로만 train 후 latent에서 oversamp'
class MoCo_mi_z_oversamp:
    def __init__(self, exper_num_, mj_num, s_mi_num, w_mi_num, K,
                 moco_batch_size, moco_epochs, moco_lr, M,
                 lincls_epochs ,csv_name):

        self.exper_num_ = exper_num_                                            # exper_num_ = 전체 실험 횟수
        self.mj_num = mj_num
        self.s_mi_num = s_mi_num
        self.w_mi_num = w_mi_num
        self.K = K                                                              # K = queue(dictionary) size
        self.moco_batch_size = moco_batch_size
        self.moco_epochs = moco_epochs
        self.moco_lr = moco_lr
        self.M = M
        self.model_path = '/model/save/moco'  # model 상위 경로 / model은 한 폴더 전부 저장
        self.plt_dir = '/plot/moco'  # plot 상위 경로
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
            query, key = moco.Augmentation(moco_x[1], moco_x[2],std_ratio=0.3)
            # query, key = moco.Augmentation(moco_x[1], moco_x[2],std_ratio=0.3)

            # query, key = moco.Augmentation_shuffle_2(moco_x,std_ratio_1=0.4, std_ratio_2=0.2)
            # query, key = moco.Aug_smote(Tr_x,Tr_y)

            print('Sampling done')

            '#2 MoCo pre-train'
            model_q = model.Encoder().to(device)
            model_k = copy.deepcopy(model_q)

            moco.MoCo_train(query, key, model_q, model_k, device, self.K, self.moco_batch_size,
                              self.moco_lr, self.moco_epochs, self.model_path, self.moco, self.M)  # self.model = model_name

            '#3 Latent plot 저장'
            # moco.latent(exper_num, Te_x, Te_y, model_q, self.model_path, self.moco, self.plt_dir, self.fig)

            '#4 Oversampling - MJ_train 갯수만큼'
            G_z1, G_y1 = moco.latent_Oversamp(Enc, moco_x, moco_y, self.moco, 900, 5)
            G_z2, G_y2 = moco.latent_Oversamp(Enc, moco_x, moco_y, self.moco, 800, 5)
            G_z3, G_y3 = moco.latent_Oversamp(Enc, moco_x, moco_y, self.moco, 800, 5)
            G_z4, G_y4 = moco.latent_Oversamp(Enc, moco_x, moco_y, self.moco, 800, 5)

            # G_z1, G_y1 = moco.latent_Oversamp(Enc, Tr_x, Tr_y, self.moco, 900, 5)
            # G_z2, G_y2 = moco.latent_Oversamp(Enc, Tr_x, Tr_y, self.moco, 800, 5)
            # G_z3, G_y3 = moco.latent_Oversamp(Enc, Tr_x, Tr_y, self.moco, 800, 5)
            # G_z4, G_y4 = moco.latent_Oversamp(Enc, Tr_x, Tr_y, self.moco, 800, 5)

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
            confusion, precision, recall, f1 = Cnn.train_eval(Train_loader, Test_loader, lincls, 0.0001, self.lincls_epochs)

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

'# mi+mj 를 전부 활용하여 moco train'
class MoCo_z_oversamp:
    def __init__(self, exper_num_, mj_num, s_mi_num, w_mi_num, K,
                 moco_batch_size, moco_epochs, moco_lr, M,
                 lincls_epochs ,csv_name):

        self.exper_num_ = exper_num_                                            # exper_num_ = 전체 실험 횟수
        self.mj_num = mj_num
        self.s_mi_num = s_mi_num
        self.w_mi_num = w_mi_num
        self.K = K                                                              # K = queue(dictionary) size
        self.moco_batch_size = moco_batch_size
        self.moco_epochs = moco_epochs
        self.moco_lr = moco_lr
        self.M = M                                                              # M = MoCo momentum value
        self.model_path = '/model/save/moco'  # model 상위 경로 / model은 한 폴더 전부 저장
        self.plt_dir = '/plot/moco'  # plot 상위 경로
        self.lincls_epochs = lincls_epochs
        self.pre_recall_f1_path = 'C:\\Users\\com\\Desktop\\pytorch\\save_performance\\MoCo\\pre_recall_f1'
        self.confusion_path = 'C:\\Users\\com\\Desktop\\pytorch\\save_performance\\MoCo\\confusion'
        self.csv_name = csv_name

    def Run(self, model_name, fig_name):
        Perform_Result = []
        Confusion_Result = []

        Enc = model.Encoder().to(device)

        for exper_num in range(self.exper_num_):
            self.moco = f'{model_name}_{exper_num + 1}.pth'  # model name
            self.fig = f'{fig_name}_{exper_num + 1}.png'     # figure name

            exper_start_time = time.time()

            print(f'{exper_num + 1}번째 {model_name} 실험 진행 중입니다 ===========================================================')

            '#1 Sampling dataset'
            Tr_x, Tr_y, Te_x, Te_y = moco.Data_load(self.mj_num, self.s_mi_num, self.w_mi_num)
            query, key = moco.Augmentation(Tr_x[0], Tr_x[1], Tr_x[2], std_ratio=0.3)

            print('Sampling done')

            '#2 MoCo train'
            model_q = model.Encoder().to(device)
            model_k = copy.deepcopy(model_q)

            moco.MoCo_train(query, key, model_q, model_k, device, self.K, self.moco_batch_size,
                            self.moco_lr, self.moco_epochs, self.model_path, self.moco, self.M)  # self.model = model_name

            '#3 Latent feature distribution plot save'
            moco.latent(exper_num, Te_x, Te_y, model_q, self.model_path, self.moco, self.plt_dir, self.fig)

            '#4 Oversampling - MJ_train 갯수만큼'
            G_z1, G_y1 = moco.Oversamp_z(Enc, Tr_x, Tr_y, self.moco, 900, 5)
            G_z2, G_y2 = moco.Oversamp_z(Enc, Tr_x, Tr_y, self.moco, 800, 5)
            G_z3, G_y3 = moco.Oversamp_z(Enc, Tr_x, Tr_y, self.moco, 800, 5)
            G_z4, G_y4 = moco.Oversamp_z(Enc, Tr_x, Tr_y, self.moco, 800, 5)

            G_z = np.concatenate((G_z1, G_z2, G_z3, G_z4))
            G_y = np.concatenate((G_y1, G_y2, G_y3, G_y4))

            # moco.latent(exper_num, Te_x, Te_y, model_q, self.model_path, self.moco, self.plt_dir, self.fig)

            '#5 Tr_x,Te_x의 latent z 구하기'
            tr_z = moco.Tr_z(Tr_x,Enc,self.moco)
            te_z = moco.Te_z(Te_x,Enc,self.moco)

            # augmentation
            Sum_Train_z = np.concatenate((tr_z, G_z))
            Sum_Train_y = np.concatenate((Tr_y[0], Tr_y[1], Tr_y[2], G_y))

            '#6 Classification perform check'
            # Classification용 Data loader
            trainset = Cnn.Custom_data(Sum_Train_z, Sum_Train_y)
            Train_loader = DataLoader(trainset, batch_size=64, shuffle=True)  # 기존 batch 64

            testset = Cnn.Custom_data(te_z, Te_y)
            Test_loader = DataLoader(testset, batch_size=32, shuffle=True)   # 기존 batch 32

            # lincls(분류모델) 불러오기
            lincls = model.Latent_lincls().to(device)

            # CNN Train ~ eval 까지 한번에
            confusion, precision, recall, f1 = Cnn.train_eval(Train_loader, Test_loader, lincls, 0.0005, self.lincls_epochs)

            perform = [precision, recall, f1]

            Perform_Result.append(perform)
            Confusion_Result.append(confusion)

            total_end_time = time.time() - exper_start_time
            print('1회 실험 소요된 시간 ... : {:.2f}'.format(total_end_time))

        # presicison, recall, f1 저장
        pre_recall_f1_path = os.path.join(self.pre_recall_f1_path,  self.csv_name)
        confusion_path = os.path.join(self.confusion_path, self.csv_name)

        if not os.path.exists(pre_recall_f1_path):
            os.mkdir(pre_recall_f1_path)

        if not os.path.exists(confusion_path):
            os.mkdir(confusion_path)

        Perform_Result = np.array(Perform_Result)
        df_1 = pd.DataFrame(Perform_Result)
        df_1.to_csv(pre_recall_f1_path, index=False, header=False)

        # confusion matrix 저장
        Confusion_Result = np.array(Confusion_Result)
        Confusion_Result = Confusion_Result.reshape((-1, 7))
        df_2 = pd.DataFrame(Confusion_Result)
        df_2.to_csv(confusion_path, index=False, header=False)

'# mi+mj 를 전부 활용하여 moco train / classfier - knn '
class MoCo_z_oversamp_knn:
    def __init__(self, exper_num_, mj_num, s_mi_num, w_mi_num, K,
                 moco_batch_size, moco_epochs, moco_lr, M,csv_name):

        self.exper_num_ = exper_num_                                            # exper_num_ = 전체 실험 횟수
        self.mj_num = mj_num
        self.s_mi_num = s_mi_num
        self.w_mi_num = w_mi_num
        self.K = K                                                              # K = queue(dictionary) size
        self.moco_batch_size = moco_batch_size
        self.moco_epochs = moco_epochs
        self.moco_lr = moco_lr
        self.M = M                                                              # M = MoCo moment
        self.model_path = '/model/save/moco'  # model 상위 경로 / model은 한 폴더 전부 저장
        self.plt_dir = '/plot/moco'  # plot 상위 경로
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
            Tr_x, Tr_y, Te_x, Te_y = moco.Data_load(self.mj_num, self.s_mi_num, self.w_mi_num)
            query, key = moco.Augmentation(Tr_x[0], Tr_x[1], Tr_x[2],std_ratio=0.3)

            # query, key = moco.Augmentation_shuffle_2(moco_x,std_ratio_1=0.4, std_ratio_2=0.2)
            # query, key = moco.Aug_smote(Tr_x,Tr_y)

            print('Sampling done')

            '#2 MoCo pre-train'
            model_q = model.Encoder().to(device)
            model_k = copy.deepcopy(model_q)

            moco.MoCo_train(query, key, model_q, model_k, device, self.K, self.moco_batch_size,
                              self.moco_lr, self.moco_epochs, self.model_path, self.moco, self.M)  # self.model = model_name

            '#3 Latent plot 저장'
            # moco.latent(exper_num, Te_x, Te_y, model_q, self.model_path, self.moco, self.plt_dir, self.fig)

            '#4 Oversampling - MJ_train 갯수만큼'
            G_z1, G_y1 = moco.latent_Oversamp(Enc, Tr_x, Tr_y, self.moco, 900, 5)
            G_z2, G_y2 = moco.latent_Oversamp(Enc, Tr_x, Tr_y, self.moco, 800, 5)
            G_z3, G_y3 = moco.latent_Oversamp(Enc, Tr_x, Tr_y, self.moco, 800, 5)
            G_z4, G_y4 = moco.latent_Oversamp(Enc, Tr_x, Tr_y, self.moco, 800, 5)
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

            '#6 Classification perform check - KNN'
            knn = KNeighborsClassifier(n_neighbors=5)
            knn.fit(Sum_Train_z, Sum_Train_y)

            # prediction
            Pred_y = knn.predict(te_z)

            confusion = confusion_matrix(Te_y, Pred_y)
            accuracy = accuracy_score(Te_y, Pred_y)

            precision_ma = precision_score(Te_y, Pred_y, average='macro')
            recall_ma = recall_score(Te_y, Pred_y, average='macro')
            f1_ma = f1_score(Te_y, Pred_y, average='macro')

            precision_ma = round(precision_ma, 2)
            recall_ma = round(recall_ma, 2)
            f1_ma = round(f1_ma, 2)

            print('accuracy:%.2f, precision:%.2f, recall:%.2f, f1_score:%.2f' % (accuracy, precision_ma, recall_ma, f1_ma))

            perform = [precision_ma, recall_ma, f1_ma]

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

class MoCo_z_oversamp_svm:
    def __init__(self, exper_num_, mj_num, s_mi_num, w_mi_num, K,
                 moco_batch_size, moco_epochs, moco_lr, M,csv_name):

        self.exper_num_ = exper_num_                                            # exper_num_ = 전체 실험 횟수
        self.mj_num = mj_num
        self.s_mi_num = s_mi_num
        self.w_mi_num = w_mi_num
        self.K = K                                                              # K = queue(dictionary) size
        self.moco_batch_size = moco_batch_size
        self.moco_epochs = moco_epochs
        self.moco_lr = moco_lr
        self.M = M                                                              # M = MoCo moment
        self.model_path = '/model/save/moco'  # model 상위 경로 / model은 한 폴더 전부 저장
        self.plt_dir = '/plot/moco'  # plot 상위 경로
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
            Tr_x, Tr_y, Te_x, Te_y = moco.Data_load(self.mj_num, self.s_mi_num, self.w_mi_num)
            query, key = moco.Augmentation(Tr_x[0], Tr_x[1], Tr_x[2],std_ratio=0.3)

            # query, key = moco.Augmentation_shuffle_2(moco_x,std_ratio_1=0.4, std_ratio_2=0.2)
            # query, key = moco.Aug_smote(Tr_x,Tr_y)

            print('Sampling done')

            '#2 MoCo pre-train'
            model_q = model.Encoder().to(device)
            model_k = copy.deepcopy(model_q)

            moco.MoCo_train(query, key, model_q, model_k, device, self.K, self.moco_batch_size,
                              self.moco_lr, self.moco_epochs, self.model_path, self.moco, self.M)  # self.model = model_name

            '#3 Latent plot 저장'
            # moco.latent(exper_num, Te_x, Te_y, model_q, self.model_path, self.moco, self.plt_dir, self.fig)

            '#4 Oversampling - MJ_train 갯수만큼'
            G_z1, G_y1 = moco.latent_Oversamp(Enc, Tr_x, Tr_y, self.moco, 900, 5)
            G_z2, G_y2 = moco.latent_Oversamp(Enc, Tr_x, Tr_y, self.moco, 800, 5)
            G_z3, G_y3 = moco.latent_Oversamp(Enc, Tr_x, Tr_y, self.moco, 800, 5)
            G_z4, G_y4 = moco.latent_Oversamp(Enc, Tr_x, Tr_y, self.moco, 800, 5)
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

            '#6 Classification perform check - SVM'
            SVM = svm.SVC(kernel='rbf').fit(Sum_Train_z, Sum_Train_y)

            # prediction
            Pred_y = SVM.predict(te_z)

            confusion = confusion_matrix(Te_y, Pred_y)
            accuracy = accuracy_score(Te_y, Pred_y)

            precision_ma = precision_score(Te_y, Pred_y, average='macro')
            recall_ma = recall_score(Te_y, Pred_y, average='macro')
            f1_ma = f1_score(Te_y, Pred_y, average='macro')

            precision_ma = round(precision_ma, 2)
            recall_ma = round(recall_ma, 2)
            f1_ma = round(f1_ma, 2)

            print('accuracy:%.2f, precision:%.2f, recall:%.2f, f1_score:%.2f' % (accuracy, precision_ma, recall_ma, f1_ma))

            perform = [precision_ma, recall_ma, f1_ma]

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

'#pre - moco / fine - deepsmote 후 latent에서 oversamp'
class MoCo_Deep_mi_z_oversamp:
    def __init__(self, exper_num_, mj_num, s_mi_num, w_mi_num, K,
                 moco_batch_size, moco_epochs, moco_lr,moco_save_loss,
                 deep_batch_size, deep_epochs, deep_lr,
                 cnn_epochs, csv_name):

        self.exper_num_ = exper_num_  # 전체 실험 횟수
        self.mj_num = mj_num
        self.s_mi_num = s_mi_num
        self.w_mi_num = w_mi_num
        self.K = K  # K = queue(dictionary) size
        self.deep_batch_size = deep_batch_size
        self.deep_epochs = deep_epochs
        self.deep_lr = deep_lr
        self.moco_batch_size = moco_batch_size
        self.moco_epochs = moco_epochs
        self.moco_lr = moco_lr
        self.moco_save_loss = moco_save_loss
        self.model_path = '/model/save/moco'  # model 상위 경로 / model은 한 폴더 전부 저장
        self.plt_dir = '/plot/moco'  # plot 상위 경로
        self.cnn_epochs = cnn_epochs
        self.csv_name = csv_name


    def Run(self, model_name, fig_name):
        Perform_Result = []
        Confusion_Result = []

        Enc = model.Encoder().to(device)
        Dec = model.Decoder().to(device)

        for exper_num in range(self.exper_num_):
            self.moco = f'{model_name}_{exper_num + 1}.pth'  # model name
            self.fig = f'{fig_name}_{exper_num + 1}.png'  # figure name

            exper_start_time = time.time()

            print(f'{exper_num + 1}번째 MoCo_Deep_mi_Z 실험 진행중입니다 ===========================================================')

            '#1 Sampling'
            moco_x,moco_y,Tr_x, Tr_y, Te_x, Te_y = moco.Data_load_2(self.mj_num, self.s_mi_num, self.w_mi_num)
            query, key = moco.Augmentation(moco_x[0], moco_x[1], moco_x[2], std_ratio=0.2)

            print('Sampling done')

            '#2 MoCo pre-train'
            model_q = model.Encoder().to(device)
            model_k = copy.deepcopy(model_q)

            moco.MoCo_train_2(query, key, model_q, model_k, device, self.K, self.moco_batch_size,
                              self.moco_lr, self.moco_epochs, self.model_path, self.moco,
                              self.moco_save_loss, temp=0.07)  # self.model = model_name

            '#3 DeepSMOTE(encoder부분만) fine -tuning'
            trained_MoCo_path = os.path.join(self.model_path, self.moco)
            Enc.load_state_dict(torch.load(trained_MoCo_path))

            # 일부 layer 파라미터 고정
            for name, param in Enc.named_parameters():
                if name in ['features.0.weight', 'features.3.weight', 'features.6.weight']:
                    param.requires_grad = False

            moco.Deep_train(Tr_x, Tr_y, Enc, Dec, self.deep_lr, self.deep_epochs, self.deep_batch_size, self.model_path)

            '#4 latent plot 저장'
            moco.latent(exper_num, Te_x, Te_y, model_q,self.model_path, f'enc_{self.deep_epochs}.pth', self.plt_dir, self.fig)

            '#5 Oversampling - MJ_train 갯수만큼'
            G_z1, G_y1 = moco.latent_Oversamp(Enc, Tr_x, Tr_y, f'enc_{self.deep_epochs}.pth', 900, 5)
            G_z2, G_y2 = moco.latent_Oversamp(Enc, Tr_x, Tr_y, f'enc_{self.deep_epochs}.pth', 800, 5)
            G_z3, G_y3 = moco.latent_Oversamp(Enc, Tr_x, Tr_y, f'enc_{self.deep_epochs}.pth', 800, 5)
            G_z4, G_y4 = moco.latent_Oversamp(Enc, Tr_x, Tr_y, f'enc_{self.deep_epochs}.pth', 800, 5)

            G_z = np.concatenate((G_z1, G_z2, G_z3, G_z4))
            G_y = np.concatenate((G_y1, G_y2, G_y3, G_y4))

            # augmentation
            tr_z = moco.latent_tr_2(Tr_x, Enc, f'enc_{self.deep_epochs}.pth')
            te_z = moco.latent_te(Te_x, Enc,  f'enc_{self.deep_epochs}.pth')

            '#6 Classification perform check'
            Sum_Train_z = np.concatenate((tr_z, G_z))
            Sum_Train_y = np.concatenate((Tr_y[0], Tr_y[1], Tr_y[2], G_y))

            '#7 Classification perform check'
            # Classification용 Data loader
            trainset = Cnn.Custom_data(Sum_Train_z, Sum_Train_y)
            Train_loader = DataLoader(trainset, batch_size=64, shuffle=True)

            testset = Cnn.Custom_data(te_z, Te_y)
            Test_loader = DataLoader(testset, batch_size=32, shuffle=True)

            # CNN 구조 불러오기
            lincls = model.Latent_CNN().to(device)

            # CNN Train ~ eval 까지 한번에
            confusion, precision, recall, f1 = Cnn.train_eval(Train_loader, Test_loader, lincls, 1e-4, self.cnn_epochs)

            perform = [precision, recall, f1]

            Perform_Result.append(perform)
            Confusion_Result.append(confusion)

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

        total_end_time = time.time() - exper_start_time
        print('1회 실험 소요된 시간 ... : {:.2f}'.format(total_end_time))

'#pre - Deep / fine -  moco 후 latent에서 oversamp'
class Deep_MoCo_mi_z_oversamp:
    def __init__(self, exper_num_, mj_num, s_mi_num, w_mi_num, K,
                 moco_batch_size, moco_epochs, moco_lr,moco_save_loss,
                 deep_batch_size, deep_epochs, deep_lr,
                 cnn_epochs, csv_name):

        self.exper_num_ = exper_num_  # 전체 실험 횟수
        self.mj_num = mj_num
        self.s_mi_num = s_mi_num
        self.w_mi_num = w_mi_num
        self.K = K  # K = queue(dictionary) size
        self.deep_batch_size = deep_batch_size
        self.deep_epochs = deep_epochs
        self.deep_lr = deep_lr
        self.moco_batch_size = moco_batch_size
        self.moco_epochs = moco_epochs
        self.moco_lr = moco_lr
        self.moco_save_loss = moco_save_loss
        self.model_path = '/model/save/moco'  # model 상위 경로 / model은 한 폴더 전부 저장
        self.plt_dir = '/plot/moco'  # plot 상위 경로
        self.cnn_epochs = cnn_epochs
        self.csv_name = csv_name

    def Run(self, model_name, fig_name):
        Perform_Result = []
        Confusion_Result = []

        Enc = model.Encoder().to(device)
        Dec = model.Decoder().to(device)

        for exper_num in range(self.exper_num_):
            self.moco = f'{model_name}_{exper_num + 1}.pth'  # model name
            self.fig = f'{fig_name}_{exper_num + 1}.png'  # figure name

            exper_start_time = time.time()

            print(f'{exper_num + 1}번째 DeepSMOTE_MoCo_Z 실험 진행중입니다 ===========================================================')

            '#1 Sampling'
            moco_x,moco_y,Tr_x, Tr_y, Te_x, Te_y = moco.Data_load_2(self.mj_num, self.s_mi_num, self.w_mi_num)
            query, key = moco.Augmentation(moco_x[0], moco_x[1], moco_x[2], std_ratio=0.2)

            print('Sampling done')

            '#2 DeepSMOTE pre-train'
            moco.Deep_train(Tr_x, Tr_y, Enc, Dec, self.deep_lr, self.deep_epochs, self.deep_batch_size, self.model_path)

            # 일부 layer 파라미터 고정

            '#3 MoCo(encoder부분만) fine-tuning'
            model_q = model.Encoder().to(device)
            model_k = copy.deepcopy(model_q)

            trained_deep_path = os.path.join(self.model_path, f'enc_{self.deep_epochs}.pth')
            model_q.load_state_dict(torch.load(trained_deep_path))

            moco.MoCo_train_2(query, key, model_q, model_k, device, self.K,self.moco_batch_size,
                              self.moco_lr, self.moco_epochs, self.model_path, self.moco,
                              self.moco_save_loss,temp=0.07)  # self.model = model_name


            '#4 latent plot 저장'
            moco.latent(exper_num, Te_x, Te_y,model_q, self.model_path, self.moco, self.plt_dir, self.fig)

            '#5 Oversampling - MJ_train 갯수만큼'
            G_z1, G_y1 = moco.latent_Oversamp(Enc, Tr_x, Tr_y, self.moco, 825, 5)
            G_z2, G_y2 = moco.latent_Oversamp(Enc, Tr_x, Tr_y, self.moco, 825, 5)
            G_z3, G_y3 = moco.latent_Oversamp(Enc, Tr_x, Tr_y, self.moco, 825, 5)
            G_z4, G_y4 = moco.latent_Oversamp(Enc, Tr_x, Tr_y, self.moco, 825, 5)

            G_z = np.concatenate((G_z1, G_z2, G_z3, G_z4))
            G_y = np.concatenate((G_y1, G_y2, G_y3, G_y4))

            # augmentation
            tr_z = moco.latent_tr_2(Tr_x, Enc, self.moco)
            te_z = moco.latent_te(Te_x, Enc, self.moco)

            '#6 Classification perform check'
            Sum_Train_z = np.concatenate((tr_z, G_z))
            Sum_Train_y = np.concatenate((Tr_y[0], Tr_y[1], Tr_y[2], G_y))

            '#7 Classification perform check'
            # Classification용 Data loader
            trainset = Cnn.Custom_data(Sum_Train_z, Sum_Train_y)
            Train_loader = DataLoader(trainset, batch_size=64, shuffle=True)

            testset = Cnn.Custom_data(te_z, Te_y)
            Test_loader = DataLoader(testset, batch_size=32, shuffle=True)

            # CNN 구조 불러오기
            lincls = model.Latent_CNN().to(device)

            # CNN Train ~ eval 까지 한번에
            confusion, precision, recall, f1 = Cnn.train_eval(Train_loader, Test_loader, lincls, 1e-4, self.cnn_epochs)

            perform = [precision, recall, f1]

            Perform_Result.append(perform)
            Confusion_Result.append(confusion)

            # presicison, recall, f1 저장
        pre_recall_f1_path = os.path.join(
            'C:\\Users\\com\\Desktop\\pytorch\\save_performance\\MoCo\\pre_recall_f1',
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

        total_end_time = time.time() - exper_start_time
        print('1회 실험 소요된 시간 ... : {:.2f}'.format(total_end_time))

'#pre - moco / fine - AE 후 latent에서 oversamp'
class MoCo_AE_z_oversamp:
    def __init__(self, exper_num_, mj_num, s_mi_num, w_mi_num,K,
                 moco_batch_size, moco_epochs, moco_lr,moco_save_loss,
                 ae_batch_size, ae_epochs, ae_lr,
                 cnn_epochs, csv_name):

        self.exper_num_ = exper_num_                                                # 전체 실험 횟수
        self.mj_num = mj_num
        self.s_mi_num = s_mi_num
        self.w_mi_num = w_mi_num
        self.K = K                                                                  # K = queue(dictionary) size
        self.ae_batch_size = ae_batch_size
        self.ae_epochs = ae_epochs
        self.ae_lr = ae_lr
        self.moco_batch_size = moco_batch_size
        self.moco_epochs = moco_epochs
        self.moco_save_loss = moco_save_loss
        self.moco_lr = moco_lr
        self.model_path = '/model/save/moco'  # model 상위 경로 / model은 한 폴더 전부 저장
        self.plt_dir = '/plot/moco'  # plot 상위 경로
        self.cnn_epochs = cnn_epochs
        self.csv_name = csv_name

    def Run(self,model_name,fig_name):

        Perform_Result = []
        Confusion_Result = []

        Enc = model.Encoder().to(device)
        Dec = model.Decoder().to(device)

        for exper_num in range(self.exper_num_):

            self.moco = f'{model_name}_{exper_num+1}.pth'                            # model name
            self.fig = f'{fig_name}_{exper_num+1}.png'                               # figure name

            exper_start_time = time.time()

            print(f'{exper_num+1}번째 MoCo_AE_Z 실험 진행중입니다 ===========================================================')

            '#1 Sampling'
            Tr_x, Tr_y, Te_x, Te_y = moco.Data_load(self.mj_num, self.s_mi_num, self.w_mi_num)
            query, key = moco.Augmentation(Tr_x[0], Tr_x[1], Tr_x[2], std_ratio=0.2)

            print('Sampling done')

            '#2 MoCo pre-train'
            model_q = model.Encoder().to(device)
            model_k = copy.deepcopy(model_q)

            moco.MoCo_train_2(query,key,model_q,model_k,device,self.K,self.moco_batch_size,
                              self.moco_lr,self.moco_epochs,self.model_path,self.moco,
                              self.moco_save_loss,temp=0.07)    #self.model = model_name


            '#3 AE(encoder부분만) fine -tuning'
            trained_MoCo_path = os.path.join(self.model_path,self.moco)
            Enc.load_state_dict(torch.load(trained_MoCo_path))
            moco.AE_train(Enc,Dec,device,Tr_x,self.ae_lr,self.ae_batch_size,self.ae_epochs)

            '#4 latent plot 저장'
            moco.latent(exper_num, Te_x, Te_y,model_q, self.model_path, f'enc_{self.ae_epochs}.pth', self.plt_dir, self.fig)

            '#5 Oversampling - MJ_train 갯수만큼'
            G_z1, G_y1 = moco.latent_Oversamp(Enc, Tr_x, Tr_y, f'enc_{self.ae_epochs}.pth', 900, 5)
            G_z2, G_y2 = moco.latent_Oversamp(Enc, Tr_x, Tr_y, f'enc_{self.ae_epochs}.pth', 800, 5)
            G_z3, G_y3 = moco.latent_Oversamp(Enc, Tr_x, Tr_y, f'enc_{self.ae_epochs}.pth', 800, 5)
            G_z4, G_y4 = moco.latent_Oversamp(Enc, Tr_x, Tr_y, f'enc_{self.ae_epochs}.pth', 800, 5)

            G_z = np.concatenate((G_z1, G_z2, G_z3, G_z4))
            G_y = np.concatenate((G_y1, G_y2, G_y3, G_y4))

            # augmentation
            tr_z = moco.latent_tr_2(Tr_x, Enc, f'enc_{self.ae_epochs}.pth')
            te_z = moco.latent_te(Te_x, Enc,  f'enc_{self.ae_epochs}.pth')

            '#6 Classification perform check'
            Sum_Train_z = np.concatenate((tr_z, G_z))
            Sum_Train_y = np.concatenate((Tr_y[0], Tr_y[1], Tr_y[2], G_y))

            '#7 Classification perform check'
            # Classification용 Data loader
            trainset = Cnn.Custom_data(Sum_Train_z, Sum_Train_y)
            Train_loader = DataLoader(trainset, batch_size=64, shuffle=True)

            testset = Cnn.Custom_data(te_z, Te_y)
            Test_loader = DataLoader(testset, batch_size=32, shuffle=True)

            # CNN 구조 불러오기
            lincls = model.Latent_CNN().to(device)

            # CNN Train ~ eval 까지 한번에
            confusion, precision, recall, f1 = Cnn.train_eval(Train_loader, Test_loader, lincls, 1e-4, self.cnn_epochs)

            perform = [precision, recall, f1]

            Perform_Result.append(perform)
            Confusion_Result.append(confusion)

            # presicison, recall, f1 저장
        pre_recall_f1_path = os.path.join(
            'C:\\Users\\com\\Desktop\\pytorch\\save_performance\\MoCo_Deep\\pre_recall_f1',
            self.csv_name)
        confusion_path = os.path.join('C:\\Users\\com\\Desktop\\pytorch\\save_performance\\MoCo_Deep\\confusion',
                                      self.csv_name)

        Perform_Result = np.array(Perform_Result)
        df_1 = pd.DataFrame(Perform_Result)
        df_1.to_csv(pre_recall_f1_path, index=False, header=False)

        # confusion matrix 저장
        Confusion_Result = np.array(Confusion_Result)
        Confusion_Result = Confusion_Result.reshape((-1, 7))
        df_2 = pd.DataFrame(Confusion_Result)
        df_2.to_csv(confusion_path, index=False, header=False)

        total_end_time = time.time() - exper_start_time
        print('1회 실험 소요된 시간 ... : {:.2f}'.format(total_end_time))

'#pre - moco / fine - deepsmote 후 latent에서 oversamp'
class MoCo_Deep_z_oversamp:
    def __init__(self, exper_num_, mj_num, s_mi_num, w_mi_num, K,
                 moco_batch_size, moco_epochs, moco_lr,moco_save_loss,
                 deep_batch_size, deep_epochs, deep_lr,
                 cnn_epochs, csv_name):

        self.exper_num_ = exper_num_  # 전체 실험 횟수
        self.mj_num = mj_num
        self.s_mi_num = s_mi_num
        self.w_mi_num = w_mi_num
        self.K = K  # K = queue(dictionary) size
        self.deep_batch_size = deep_batch_size
        self.deep_epochs = deep_epochs
        self.deep_lr = deep_lr
        self.moco_batch_size = moco_batch_size
        self.moco_epochs = moco_epochs
        self.moco_lr = moco_lr
        self.moco_save_loss = moco_save_loss
        self.model_path = '/model/save/moco'  # model 상위 경로 / model은 한 폴더 전부 저장
        self.plt_dir = '/plot/moco'  # plot 상위 경로
        self.cnn_epochs = cnn_epochs
        self.csv_name = csv_name


    def Run(self, model_name, fig_name):
        Perform_Result = []
        Confusion_Result = []

        Enc = model.Encoder().to(device)
        Dec = model.Decoder().to(device)

        for exper_num in range(self.exper_num_):
            self.moco = f'{model_name}_{exper_num + 1}.pth'  # model name
            self.fig = f'{fig_name}_{exper_num + 1}.png'  # figure name

            exper_start_time = time.time()

            print(f'{exper_num + 1}번째 MoCo_Deep_Z 실험 진행중입니다 ===========================================================')

            '#1 Sampling'
            Tr_x, Tr_y, Te_x, Te_y = moco.Data_load(self.mj_num, self.s_mi_num, self.w_mi_num)
            query, key = moco.Augmentation(Tr_x[0], Tr_x[1], Tr_x[2], std_ratio=0.2)

            print('Sampling done')

            '#2 MoCo pre-train'
            model_q = model.Encoder().to(device)
            model_k = copy.deepcopy(model_q)

            moco.MoCo_train_2(query, key, model_q, model_k, device, self.K, self.moco_batch_size,
                              self.moco_lr, self.moco_epochs, self.model_path, self.moco,
                              self.moco_save_loss, temp=0.07)  # self.model = model_name

            '#3 DeepSMOTE(encoder부분만) fine -tuning'
            trained_MoCo_path = os.path.join(self.model_path, self.moco)
            Enc.load_state_dict(torch.load(trained_MoCo_path))

            moco.Deep_train(Tr_x, Tr_y, Enc, Dec, self.deep_lr, self.deep_epochs, self.deep_batch_size, self.model_path)

            '#4 latent plot 저장'
            moco.latent(exper_num, Te_x, Te_y, model_q,self.model_path, f'enc_{self.deep_epochs}.pth', self.plt_dir, self.fig)

            '#5 Oversampling - MJ_train 갯수만큼'
            G_z1, G_y1 = moco.latent_Oversamp(Enc, Tr_x, Tr_y, f'enc_{self.deep_epochs}.pth', 900, 5)
            G_z2, G_y2 = moco.latent_Oversamp(Enc, Tr_x, Tr_y, f'enc_{self.deep_epochs}.pth', 800, 5)
            G_z3, G_y3 = moco.latent_Oversamp(Enc, Tr_x, Tr_y, f'enc_{self.deep_epochs}.pth', 800, 5)
            G_z4, G_y4 = moco.latent_Oversamp(Enc, Tr_x, Tr_y, f'enc_{self.deep_epochs}.pth', 800, 5)

            G_z = np.concatenate((G_z1, G_z2, G_z3, G_z4))
            G_y = np.concatenate((G_y1, G_y2, G_y3, G_y4))

            # augmentation
            tr_z = moco.latent_tr_2(Tr_x, Enc, f'enc_{self.deep_epochs}.pth')
            te_z = moco.latent_te(Te_x, Enc,  f'enc_{self.deep_epochs}.pth')

            '#6 Classification perform check'
            Sum_Train_z = np.concatenate((tr_z, G_z))
            Sum_Train_y = np.concatenate((Tr_y[0], Tr_y[1], Tr_y[2], G_y))

            '#7 Classification perform check'
            # Classification용 Data loader
            trainset = Cnn.Custom_data(Sum_Train_z, Sum_Train_y)
            Train_loader = DataLoader(trainset, batch_size=64, shuffle=True)

            testset = Cnn.Custom_data(te_z, Te_y)
            Test_loader = DataLoader(testset, batch_size=32, shuffle=True)

            # CNN 구조 불러오기
            lincls = model.Latent_CNN().to(device)

            # CNN Train ~ eval 까지 한번에
            confusion, precision, recall, f1 = Cnn.train_eval(Train_loader, Test_loader, lincls, 1e-4, self.cnn_epochs)

            perform = [precision, recall, f1]

            Perform_Result.append(perform)
            Confusion_Result.append(confusion)

            # presicison, recall, f1 저장
        pre_recall_f1_path = os.path.join('C:\\Users\\com\\Desktop\\pytorch\\save_performance\\MoCo_Deep\\pre_recall_f1',
            self.csv_name)
        confusion_path = os.path.join('C:\\Users\\com\\Desktop\\pytorch\\save_performance\\MoCo_Deep\\confusion',
                                      self.csv_name)

        Perform_Result = np.array(Perform_Result)
        df_1 = pd.DataFrame(Perform_Result)
        df_1.to_csv(pre_recall_f1_path, index=False, header=False)

        # confusion matrix 저장
        Confusion_Result = np.array(Confusion_Result)
        Confusion_Result = Confusion_Result.reshape((-1, 7))
        df_2 = pd.DataFrame(Confusion_Result)
        df_2.to_csv(confusion_path, index=False, header=False)

        total_end_time = time.time() - exper_start_time
        print('1회 실험 소요된 시간 ... : {:.2f}'.format(total_end_time))

'#pre - moco / fine - deepsmote(마지막 conv 전까지 freeze) 후 latent에서 oversamp'
class MoCo_Deep_z_oversamp_2:
    def __init__(self, exper_num_, mj_num, s_mi_num, w_mi_num, K,
                 moco_batch_size, moco_epochs, moco_lr,moco_save_loss,
                 deep_batch_size, deep_epochs, deep_lr,
                 cnn_epochs, csv_name):

        self.exper_num_ = exper_num_  # 전체 실험 횟수
        self.mj_num = mj_num
        self.s_mi_num = s_mi_num
        self.w_mi_num = w_mi_num
        self.K = K  # K = queue(dictionary) size
        self.deep_batch_size = deep_batch_size
        self.deep_epochs = deep_epochs
        self.deep_lr = deep_lr
        self.moco_batch_size = moco_batch_size
        self.moco_epochs = moco_epochs
        self.moco_lr = moco_lr
        self.moco_save_loss = moco_save_loss
        self.model_path = '/model/save/moco'  # model 상위 경로 / model은 한 폴더 전부 저장
        self.plt_dir = '/plot/moco'  # plot 상위 경로
        self.cnn_epochs = cnn_epochs
        self.csv_name = csv_name


    def Run(self, model_name, fig_name):
        Perform_Result = []
        Confusion_Result = []

        Enc = model.Encoder().to(device)
        Dec = model.Decoder().to(device)

        for exper_num in range(self.exper_num_):
            self.moco = f'{model_name}_{exper_num + 1}.pth'  # model name
            self.fig = f'{fig_name}_{exper_num + 1}.png'  # figure name

            exper_start_time = time.time()

            print(f'{exper_num + 1}번째 MoCo_Deep_Z 실험 진행중입니다 ===========================================================')

            '#1 Sampling'
            Tr_x, Tr_y, Te_x, Te_y = moco.Data_load(self.mj_num, self.s_mi_num, self.w_mi_num)
            query, key = moco.Augmentation(Tr_x[0], Tr_x[1], Tr_x[2], std_ratio=0.2)

            print('Sampling done')

            '#2 MoCo pre-train'
            model_q = model.Encoder().to(device)
            model_k = copy.deepcopy(model_q)

            moco.MoCo_train_2(query, key, model_q, model_k, device, self.K, self.moco_batch_size,
                              self.moco_lr, self.moco_epochs, self.model_path, self.moco,
                              self.moco_save_loss, temp=0.07)  # self.model = model_name

            '#3 DeepSMOTE(encoder부분만) fine -tuning'
            trained_MoCo_path = os.path.join(self.model_path, self.moco)
            Enc.load_state_dict(torch.load(trained_MoCo_path))

            # 일부 layer 파라미터 고정
            for name, param in Enc.named_parameters():
                if name in ['features.0.weight', 'features.3.weight', 'features.6.weight']:
                    param.requires_grad = False

            moco.Deep_train(Tr_x, Tr_y, Enc, Dec, self.deep_lr, self.deep_epochs, self.deep_batch_size, self.model_path)

            '#4 latent plot 저장'
            moco.latent(exper_num, Te_x, Te_y, model_q,self.model_path, f'enc_{self.deep_epochs}.pth', self.plt_dir, self.fig)

            '#5 Oversampling - MJ_train 갯수만큼'
            G_z1, G_y1 = moco.latent_Oversamp(Enc, Tr_x, Tr_y, f'enc_{self.deep_epochs}.pth', 825, 5)
            G_z2, G_y2 = moco.latent_Oversamp(Enc, Tr_x, Tr_y, f'enc_{self.deep_epochs}.pth', 825, 5)
            G_z3, G_y3 = moco.latent_Oversamp(Enc, Tr_x, Tr_y, f'enc_{self.deep_epochs}.pth', 825, 5)
            G_z4, G_y4 = moco.latent_Oversamp(Enc, Tr_x, Tr_y, f'enc_{self.deep_epochs}.pth', 825, 5)

            G_z = np.concatenate((G_z1, G_z2, G_z3, G_z4))
            G_y = np.concatenate((G_y1, G_y2, G_y3, G_y4))

            # augmentation
            tr_z = moco.latent_tr_2(Tr_x, Enc, f'enc_{self.deep_epochs}.pth')
            te_z = moco.latent_te(Te_x, Enc,  f'enc_{self.deep_epochs}.pth')

            '#6 Classification perform check'
            Sum_Train_z = np.concatenate((tr_z, G_z))
            Sum_Train_y = np.concatenate((Tr_y[0], Tr_y[1], Tr_y[2], G_y))

            '#7 Classification perform check'
            # Classification용 Data loader
            trainset = Cnn.Custom_data(Sum_Train_z, Sum_Train_y)
            Train_loader = DataLoader(trainset, batch_size=64, shuffle=True)

            testset = Cnn.Custom_data(te_z, Te_y)
            Test_loader = DataLoader(testset, batch_size=32, shuffle=True)

            # CNN 구조 불러오기
            lincls = model.Latent_CNN().to(device)

            # CNN Train ~ eval 까지 한번에
            confusion, precision, recall, f1 = Cnn.train_eval(Train_loader, Test_loader, lincls, 1e-4, self.cnn_epochs)

            perform = [precision, recall, f1]

            Perform_Result.append(perform)
            Confusion_Result.append(confusion)

            # presicison, recall, f1 저장
        pre_recall_f1_path = os.path.join('C:\\Users\\com\\Desktop\\pytorch\\save_performance\\MoCo_Deep\\pre_recall_f1',
            self.csv_name)
        confusion_path = os.path.join('C:\\Users\\com\\Desktop\\pytorch\\save_performance\\MoCo_Deep\\confusion',
                                      self.csv_name)

        Perform_Result = np.array(Perform_Result)
        df_1 = pd.DataFrame(Perform_Result)
        df_1.to_csv(pre_recall_f1_path, index=False, header=False)

        # confusion matrix 저장
        Confusion_Result = np.array(Confusion_Result)
        Confusion_Result = Confusion_Result.reshape((-1, 7))
        df_2 = pd.DataFrame(Confusion_Result)
        df_2.to_csv(confusion_path, index=False, header=False)

        total_end_time = time.time() - exper_start_time
        print('1회 실험 소요된 시간 ... : {:.2f}'.format(total_end_time))

'#pre - AE / fine -  moco 후 latent에서 oversamp'
class AE_MoCo_z_oversamp:
    def __init__(self, exper_num_,mj_num, s_mi_num, w_mi_num,K,
                 ae_batch_size,ae_epochs,ae_lr,
                 moco_batch_size,moco_epochs,moco_lr,moco_save_loss,
                 cnn_epochs,csv_name):

        self.exper_num_ = exper_num_                                                # 전체 실험 횟수
        self.mj_num = mj_num
        self.s_mi_num = s_mi_num
        self.w_mi_num = w_mi_num
        self.K = K                                                                  # K = queue(dictionary) size
        self.ae_batch_size = ae_batch_size
        self.ae_epochs = ae_epochs
        self.ae_lr = ae_lr
        self.moco_batch_size = moco_batch_size
        self.moco_epochs = moco_epochs
        self.moco_lr = moco_lr
        self.moco_save_loss = moco_save_loss
        self.model_path = '/model/save/moco'  # model 상위 경로 / model은 한 폴더 전부 저장
        self.plt_dir = '/plot/moco'  # plot 상위 경로
        self.cnn_epochs = cnn_epochs
        self.csv_name = csv_name                                                    # perform을 저장할 csv name

    def Run(self,model_name,fig_name):

        Perform_Result = []
        Confusion_Result = []

        Enc = model.Encoder().to(device)
        Dec = model.Decoder().to(device)

        for exper_num in range(self.exper_num_):

            self.moco = f'{model_name}_{exper_num+1}.pth'                            # model name
            self.fig = f'{fig_name}_{exper_num+1}.png'                               # figure name

            exper_start_time = time.time()

            print(f'{exper_num+1}번째 AE_MoCo_Z 실험 진행중입니다 ===========================================================')

            '#1 Sampling'
            Tr_x, Tr_y, Te_x, Te_y = moco.Data_load(self.mj_num, self.s_mi_num, self.w_mi_num)
            query, key = moco.Augmentation(Tr_x[0], Tr_x[1], Tr_x[2], std_ratio=0.2)

            print('Sampling done')

            '#2 AE pre-train -> enc, dec 학습 후 저장'
            moco.AE_train(Enc,Dec,device,Tr_x,self.ae_lr,self.ae_batch_size,self.ae_epochs)

            '#3 MoCo fine-tuning'
            #pre-trained model(enc) load
            model_q = model.Encoder().to(device)
            trained_enc_path = os.path.join(self.model_path, f'enc_{self.ae_epochs}.pth')
            model_q.load_state_dict(torch.load(trained_enc_path))

            model_k = copy.deepcopy(model_q)

            #model(enc) fine-tuning
            moco.MoCo_train_2(query,key,model_q,model_k,device,self.K,self.moco_batch_size,
                              self.moco_lr,self.moco_epochs,self.model_path,self.moco,self.moco_save_loss,temp=0.07)    #self.model = model_name

            '#4 latent plot 저장'
            moco.latent(exper_num, Te_x, Te_y, model_q,self.model_path, self.moco, self.plt_dir, self.fig)

            '#5 Oversampling - MJ_train 갯수만큼'
            G_z1, G_y1 = moco.latent_Oversamp(Enc, Tr_x, Tr_y, self.moco, 900, 5)
            G_z2, G_y2 = moco.latent_Oversamp(Enc, Tr_x, Tr_y, self.moco, 800, 5)
            G_z3, G_y3 = moco.latent_Oversamp(Enc, Tr_x, Tr_y, self.moco, 800, 5)
            G_z4, G_y4 = moco.latent_Oversamp(Enc, Tr_x, Tr_y, self.moco, 800, 5)

            G_z = np.concatenate((G_z1, G_z2, G_z3, G_z4))
            G_y = np.concatenate((G_y1, G_y2, G_y3, G_y4))

            # augmentation
            tr_z = moco.latent_tr_2(Tr_x, Enc, self.moco)
            te_z = moco.latent_te(Te_x, Enc, self.moco)

            Sum_Train_z = np.concatenate((tr_z, G_z))
            Sum_Train_y = np.concatenate((Tr_y[0], Tr_y[1], Tr_y[2], G_y))

            '#6 Classification perform check'
            trainset = Cnn.Custom_data(Sum_Train_z, Sum_Train_y)
            Train_loader = DataLoader(trainset, batch_size=64, shuffle=True)

            testset = Cnn.Custom_data(te_z, Te_y)
            Test_loader = DataLoader(testset, batch_size=32, shuffle=True)

            # CNN 구조 불러오기
            lincls = model.Latent_CNN().to(device)

            # CNN Train ~ eval 까지 한번에
            confusion, precision, recall, f1 = Cnn.train_eval(Train_loader, Test_loader, lincls, 1e-4, self.cnn_epochs)

            perform = [precision, recall, f1]

            Perform_Result.append(perform)
            Confusion_Result.append(confusion)

            # presicison, recall, f1 저장
        pre_recall_f1_path = os.path.join(
            'C:\\Users\\com\\Desktop\\pytorch\\save_performance\\MoCo_Deep\\pre_recall_f1',
            self.csv_name)
        confusion_path = os.path.join('C:\\Users\\com\\Desktop\\pytorch\\save_performance\\MoCo_Deep\\confusion',
                                      self.csv_name)

        Perform_Result = np.array(Perform_Result)
        df_1 = pd.DataFrame(Perform_Result)
        df_1.to_csv(pre_recall_f1_path, index=False, header=False)

        # confusion matrix 저장
        Confusion_Result = np.array(Confusion_Result)
        Confusion_Result = Confusion_Result.reshape((-1, 7))
        df_2 = pd.DataFrame(Confusion_Result)
        df_2.to_csv(confusion_path, index=False, header=False)

        total_end_time = time.time() - exper_start_time
        print('1회 실험 소요된 시간 ... : {:.2f}'.format(total_end_time))

'#pre - Deep / fine -  moco 후 latent에서 oversamp'
class Deep_MoCo_z_oversamp:
    def __init__(self, exper_num_, mj_num, s_mi_num, w_mi_num, K,
                 moco_batch_size, moco_epochs, moco_lr,moco_save_loss,
                 deep_batch_size, deep_epochs, deep_lr,
                 cnn_epochs, csv_name):

        self.exper_num_ = exper_num_  # 전체 실험 횟수
        self.mj_num = mj_num
        self.s_mi_num = s_mi_num
        self.w_mi_num = w_mi_num
        self.K = K  # K = queue(dictionary) size
        self.deep_batch_size = deep_batch_size
        self.deep_epochs = deep_epochs
        self.deep_lr = deep_lr
        self.moco_batch_size = moco_batch_size
        self.moco_epochs = moco_epochs
        self.moco_lr = moco_lr
        self.moco_save_loss = moco_save_loss
        self.model_path = '/model/save/moco'  # model 상위 경로 / model은 한 폴더 전부 저장
        self.plt_dir = '/plot/moco'  # plot 상위 경로
        self.cnn_epochs = cnn_epochs
        self.csv_name = csv_name

    def Run(self, model_name, fig_name):
        Perform_Result = []
        Confusion_Result = []

        Enc = model.Encoder().to(device)
        Dec = model.Decoder().to(device)

        for exper_num in range(self.exper_num_):
            self.moco = f'{model_name}_{exper_num + 1}.pth'  # model name
            self.fig = f'{fig_name}_{exper_num + 1}.png'  # figure name

            exper_start_time = time.time()

            print(f'{exper_num + 1}번째 DeepSMOTE_MoCo_Z 실험 진행중입니다 ===========================================================')

            '#1 Sampling'
            Tr_x, Tr_y, Te_x, Te_y = moco.Data_load(self.mj_num, self.s_mi_num, self.w_mi_num)
            query, key = moco.Augmentation(Tr_x[0], Tr_x[1], Tr_x[2], std_ratio=0.2)

            print('Sampling done')

            '#2 DeepSMOTE pre-train'
            moco.Deep_train(Tr_x, Tr_y, Enc, Dec, self.deep_lr, self.deep_epochs, self.deep_batch_size, self.model_path)

            # 일부 layer 파라미터 고정

            '#3 MoCo(encoder부분만) fine-tuning'
            model_q = model.Encoder().to(device)
            model_k = copy.deepcopy(model_q)

            trained_deep_path = os.path.join(self.model_path, f'enc_{self.deep_epochs}.pth')
            model_q.load_state_dict(torch.load(trained_deep_path))

            moco.MoCo_train_2(query, key, model_q, model_k, device, self.K,self.moco_batch_size,
                              self.moco_lr, self.moco_epochs, self.model_path, self.moco,
                              self.moco_save_loss,temp=0.07)  # self.model = model_name


            '#4 latent plot 저장'
            moco.latent(exper_num, Te_x, Te_y,model_q, self.model_path, self.moco, self.plt_dir, self.fig)

            '#5 Oversampling - MJ_train 갯수만큼'
            G_z1, G_y1 = moco.latent_Oversamp(Enc, Tr_x, Tr_y, self.moco, 825, 5)
            G_z2, G_y2 = moco.latent_Oversamp(Enc, Tr_x, Tr_y, self.moco, 825, 5)
            G_z3, G_y3 = moco.latent_Oversamp(Enc, Tr_x, Tr_y, self.moco, 825, 5)
            G_z4, G_y4 = moco.latent_Oversamp(Enc, Tr_x, Tr_y, self.moco, 825, 5)

            G_z = np.concatenate((G_z1, G_z2, G_z3, G_z4))
            G_y = np.concatenate((G_y1, G_y2, G_y3, G_y4))

            # augmentation
            tr_z = moco.latent_tr_2(Tr_x, Enc, self.moco)
            te_z = moco.latent_te(Te_x, Enc, self.moco)

            '#6 Classification perform check'
            Sum_Train_z = np.concatenate((tr_z, G_z))
            Sum_Train_y = np.concatenate((Tr_y[0], Tr_y[1], Tr_y[2], G_y))

            '#7 Classification perform check'
            # Classification용 Data loader
            trainset = Cnn.Custom_data(Sum_Train_z, Sum_Train_y)
            Train_loader = DataLoader(trainset, batch_size=64, shuffle=True)

            testset = Cnn.Custom_data(te_z, Te_y)
            Test_loader = DataLoader(testset, batch_size=32, shuffle=True)

            # CNN 구조 불러오기
            lincls = model.Latent_CNN().to(device)

            # CNN Train ~ eval 까지 한번에
            confusion, precision, recall, f1 = Cnn.train_eval(Train_loader, Test_loader, lincls, 1e-4, self.cnn_epochs)

            perform = [precision, recall, f1]

            Perform_Result.append(perform)
            Confusion_Result.append(confusion)

            # presicison, recall, f1 저장
        pre_recall_f1_path = os.path.join(
            'C:\\Users\\com\\Desktop\\pytorch\\save_performance\\MoCo_Deep\\pre_recall_f1',
            self.csv_name)
        confusion_path = os.path.join('C:\\Users\\com\\Desktop\\pytorch\\save_performance\\MoCo_Deep\\confusion',
                                      self.csv_name)

        Perform_Result = np.array(Perform_Result)
        df_1 = pd.DataFrame(Perform_Result)
        df_1.to_csv(pre_recall_f1_path, index=False, header=False)

        # confusion matrix 저장
        Confusion_Result = np.array(Confusion_Result)
        Confusion_Result = Confusion_Result.reshape((-1, 7))
        df_2 = pd.DataFrame(Confusion_Result)
        df_2.to_csv(confusion_path, index=False, header=False)

        total_end_time = time.time() - exper_start_time
        print('1회 실험 소요된 시간 ... : {:.2f}'.format(total_end_time))

'#pre - Deep / fine -  moco(마지막 conv전까지 freeze) 후 latent에서 oversamp'
class Deep_MoCo_z_oversamp_2:
    def __init__(self, exper_num_, mj_num, s_mi_num, w_mi_num, K,
                 moco_batch_size, moco_epochs, moco_lr, moco_save_loss,
                 deep_batch_size, deep_epochs, deep_lr,
                 cnn_epochs, csv_name):

        self.exper_num_ = exper_num_  # 전체 실험 횟수
        self.mj_num = mj_num
        self.s_mi_num = s_mi_num
        self.w_mi_num = w_mi_num
        self.K = K  # K = queue(dictionary) size
        self.deep_batch_size = deep_batch_size
        self.deep_epochs = deep_epochs
        self.deep_lr = deep_lr
        self.moco_batch_size = moco_batch_size
        self.moco_epochs = moco_epochs
        self.moco_lr = moco_lr
        self.moco_save_loss = moco_save_loss
        self.model_path = '/model/save/moco'  # model 상위 경로 / model은 한 폴더 전부 저장
        self.plt_dir = '/plot/moco'  # plot 상위 경로
        self.cnn_epochs = cnn_epochs
        self.csv_name = csv_name

    def Run(self, model_name, fig_name):
        Perform_Result = []
        Confusion_Result = []

        Enc = model.Encoder().to(device)
        Dec = model.Decoder().to(device)

        for exper_num in range(self.exper_num_):
            self.moco = f'{model_name}_{exper_num + 1}.pth'  # model name
            self.fig = f'{fig_name}_{exper_num + 1}.png'  # figure name

            exper_start_time = time.time()

            print(
                f'{exper_num + 1}번째 DeepSMOTE_MoCo_Z 실험 진행중입니다 ===========================================================')

            '#1 Sampling'
            Tr_x, Tr_y, Te_x, Te_y = moco.Data_load(self.mj_num, self.s_mi_num, self.w_mi_num)
            query, key = moco.Augmentation(Tr_x[0], Tr_x[1], Tr_x[2], std_ratio=0.2)

            print('Sampling done')

            '#2 DeepSMOTE pre-train'
            moco.Deep_train(Tr_x, Tr_y, Enc, Dec, self.deep_lr, self.deep_epochs, self.deep_batch_size, self.model_path)

            # 일부 layer 파라미터 고정

            '#3 MoCo(encoder부분만) fine-tuning'
            model_q = model.Encoder().to(device)
            model_k = copy.deepcopy(model_q)

            trained_deep_path = os.path.join(self.model_path, f'enc_{self.deep_epochs}.pth')
            model_q.load_state_dict(torch.load(trained_deep_path))

            for name, param in model_q.named_parameters():
                if name in ['features.0.weight', 'features.3.weight', 'features.6.weight','features.9.weight']:
                    param.requires_grad = False

            moco.MoCo_train_2(query, key, model_q, model_k, device, self.K, self.moco_batch_size,
                              self.moco_lr, self.moco_epochs, self.model_path, self.moco,
                              self.moco_save_loss, temp=0.07)  # self.model = model_name

            '#4 latent plot 저장'
            moco.latent(exper_num, Te_x, Te_y, model_q, self.model_path, self.moco, self.plt_dir, self.fig)

            '#5 Oversampling - MJ_train 갯수만큼'
            G_z1, G_y1 = moco.latent_Oversamp(Enc, Tr_x, Tr_y, self.moco, 850, 5)
            G_z2, G_y2 = moco.latent_Oversamp(Enc, Tr_x, Tr_y, self.moco, 850, 5)
            G_z3, G_y3 = moco.latent_Oversamp(Enc, Tr_x, Tr_y, self.moco, 850, 5)
            G_z4, G_y4 = moco.latent_Oversamp(Enc, Tr_x, Tr_y, self.moco, 850, 5)

            G_z = np.concatenate((G_z1, G_z2, G_z3, G_z4))
            G_y = np.concatenate((G_y1, G_y2, G_y3, G_y4))

            # augmentation
            tr_z = moco.latent_tr_2(Tr_x, Enc, self.moco)
            te_z = moco.latent_te(Te_x, Enc, self.moco)

            '#6 Classification perform check'
            Sum_Train_z = np.concatenate((tr_z, G_z))
            Sum_Train_y = np.concatenate((Tr_y[0], Tr_y[1], Tr_y[2], G_y))

            '#7 Classification perform check'
            # Classification용 Data loader
            trainset = Cnn.Custom_data(Sum_Train_z, Sum_Train_y)
            Train_loader = DataLoader(trainset, batch_size=64, shuffle=True)

            testset = Cnn.Custom_data(te_z, Te_y)
            Test_loader = DataLoader(testset, batch_size=32, shuffle=True)

            # CNN 구조 불러오기
            lincls = model.Latent_CNN().to(device)

            # CNN Train ~ eval 까지 한번에
            confusion, precision, recall, f1 = Cnn.train_eval(Train_loader, Test_loader, lincls, 1e-4, self.cnn_epochs)

            perform = [precision, recall, f1]

            Perform_Result.append(perform)
            Confusion_Result.append(confusion)

            # presicison, recall, f1 저장
        pre_recall_f1_path = os.path.join(
            'C:\\Users\\com\\Desktop\\pytorch\\save_performance\\MoCo_Deep\\pre_recall_f1',
            self.csv_name)
        confusion_path = os.path.join('C:\\Users\\com\\Desktop\\pytorch\\save_performance\\MoCo_Deep\\confusion',
                                      self.csv_name)

        Perform_Result = np.array(Perform_Result)
        df_1 = pd.DataFrame(Perform_Result)
        df_1.to_csv(pre_recall_f1_path, index=False, header=False)

        # confusion matrix 저장
        Confusion_Result = np.array(Confusion_Result)
        Confusion_Result = Confusion_Result.reshape((-1, 7))
        df_2 = pd.DataFrame(Confusion_Result)
        df_2.to_csv(confusion_path, index=False, header=False)

        total_end_time = time.time() - exper_start_time
        print('1회 실험 소요된 시간 ... : {:.2f}'.format(total_end_time))

#1 pre trained = MoCo_AE / fine tuning = Deep
class MoCo_AE_Deep_latent:
    def __init__(self, exper_num_, mj_num, s_mi_num, w_mi_num, K,
                 moco_batch_size, moco_epochs, moco_lr,
                 deep_batch_size, deep_epochs, deep_lr,
                 cnn_epochs, csv_name):

        self.exper_num_ = exper_num_                            # 전체 실험 횟수
        self.mj_num = mj_num
        self.s_mi_num = s_mi_num
        self.w_mi_num = w_mi_num
        self.K = K                                              # K = queue(dictionary) size
        self.moco_batch_size = moco_batch_size
        self.moco_epochs = moco_epochs
        self.moco_lr = moco_lr
        self.deep_batch_size = deep_batch_size
        self.deep_epochs = deep_epochs
        self.deep_lr = deep_lr
        self.model_path = '/model/save/moco'  # model 상위 경로 / model은 한 폴더 전부 저장
        self.plt_dir = '/plot/moco'  # plot 상위 경로
        self.cnn_epochs = cnn_epochs
        self.csv_name = csv_name

    def Run(self, fig_name):
        Perform_Result = []
        Confusion_Result = []

        Enc = model.Encoder().to(device)
        Dec = model.Decoder().to(device)

        for exper_num in range(self.exper_num_):
            moco_name = f'moco_{exper_num + 1}.pth'
            dec_name = f'dec_{exper_num + 1}.pth'
            self.fig = f'{fig_name}_{exper_num + 1}.png'    # figure name

            exper_start_time = time.time()

            print(f'{exper_num + 1}번째 MoCoAE_DeepSMOTE 실험 진행중입니다 ===========================================================')

            '#1 Sampling'
            moco_tr,Tr_x, Tr_y, Te_x, Te_y = moco.Data_load_2(self.mj_num, self.s_mi_num, self.w_mi_num)
            query, key = moco.Augmentation_2(moco_tr[0], moco_tr[1], moco_tr[2], std_ratio=0.3)

            print('Sampling done')

            '#2 MoCo pre-train'
            model_q = model.Encoder().to(device)
            model_k = copy.deepcopy(model_q)

            moco.MoCo_AE(query, key, model_q, model_k, Dec, device, self.K,
                         self.moco_batch_size, self.moco_lr, self.moco_epochs,self.model_path,moco_name,dec_name)

            '#3 DeepSMOTE(encoder부분만) fine -tuning'
            trained_MoCo_path = os.path.join(self.model_path, moco_name)
            Enc.load_state_dict(torch.load(trained_MoCo_path))

            trained_dec_path = os.path.join(self.model_path, dec_name)
            Dec.load_state_dict(torch.load(trained_dec_path))

            moco.Deep_train(Tr_x, Tr_y, Enc, Dec, self.deep_lr, self.deep_epochs, self.deep_batch_size, self.model_path)

            '#4 latent plot 저장'
            moco.latent(exper_num, Te_x, Te_y, self.model_path, f'enc_{self.deep_epochs}.pth', self.plt_dir, self.fig)

            '#5 Oversampling - MJ_train 갯수만큼'
            G_x1, G_y1 = moco.Oversamp(Enc, Dec, Tr_x, Tr_y, f'enc_{self.deep_epochs}.pth',
                                       f'dec_{self.deep_epochs}.pth', 900, 5)
            G_x2, G_y2 = moco.Oversamp(Enc, Dec, Tr_x, Tr_y, f'enc_{self.deep_epochs}.pth',
                                       f'dec_{self.deep_epochs}.pth', 800, 5)
            G_x3, G_y3 = moco.Oversamp(Enc, Dec, Tr_x, Tr_y, f'enc_{self.deep_epochs}.pth',
                                       f'dec_{self.deep_epochs}.pth', 800, 5)
            G_x4, G_y4 = moco.Oversamp(Enc, Dec, Tr_x, Tr_y, f'enc_{self.deep_epochs}.pth',
                                       f'dec_{self.deep_epochs}.pth', 800, 5)

            G_x = np.concatenate((G_x1, G_x2, G_x3, G_x4))
            G_y = np.concatenate((G_y1, G_y2, G_y3, G_y4))

            # augmentation
            Sum_Train_x = np.concatenate((Tr_x[0], Tr_x[1], Tr_x[2], G_x))
            Sum_Train_y = np.concatenate((Tr_y[0], Tr_y[1], Tr_y[2], G_y))

            '#6 latent space'


            '#7 Classification perform check'
            # Classification용 Data loader
            train_loader, test_loader = Cnn.OneD_Data_loader(Sum_Train_x, Sum_Train_y, Te_x, Te_y, 64, 32, 1)

            # CNN 구조 불러오기
            cnn = Cnn.OneD_CNN_first().to(device)

            # CNN Train ~ eval 까지 한번에
            confusion, precision, recall, f1 = Cnn.train_eval(train_loader, test_loader, cnn, 1e-4, self.cnn_epochs)

            perform = [precision, recall, f1]

            Perform_Result.append(perform)
            Confusion_Result.append(confusion)

            # presicison, recall, f1 저장
        pre_recall_f1_path = os.path.join('C:\\Users\\com\\Desktop\\pytorch\\save_performance\\MoCo_Deep\\pre_recall_f1',
                                          self.csv_name)
        confusion_path = os.path.join('C:\\Users\\com\\Desktop\\pytorch\\save_performance\\MoCo_Deep\\confusion',
                                      self.csv_name)

        Perform_Result = np.array(Perform_Result)
        df_1 = pd.DataFrame(Perform_Result)
        df_1.to_csv(pre_recall_f1_path, index=False, header=False)

        # confusion matrix 저장
        Confusion_Result = np.array(Confusion_Result)
        Confusion_Result = Confusion_Result.reshape((-1, 7))
        df_2 = pd.DataFrame(Confusion_Result)
        df_2.to_csv(confusion_path, index=False, header=False)

        total_end_time = time.time() - exper_start_time
        print('1회 실험 소요된 시간 ... : {:.2f}'.format(total_end_time))

class Deep_MoCo_end_to_end:
    def __init__(self, exper_num_, mj_num, s_mi_num, w_mi_num, K,
                 batch_size, epochs,lr_,
                 cnn_epochs, csv_name):
        self.exper_num_ = exper_num_  # 전체 실험 횟수
        self.mj_num = mj_num
        self.s_mi_num = s_mi_num
        self.w_mi_num = w_mi_num
        self.K = K  # K = queue(dictionary) size
        self.batch_size = batch_size
        self.epochs = epochs
        self.lr= lr_
        self.model_path = '/model/save/moco'  # model 상위 경로 / model은 한 폴더 전부 저장
        self.plt_dir = '/plot/moco'  # plot 상위 경로
        self.cnn_epochs = cnn_epochs
        self.csv_name = csv_name

    def Run(self, fig_name):
        Perform_Result = []
        Confusion_Result = []

        Enc = model.Encoder().to(device)
        Dec = model.Decoder().to(device)

        for exper_num in range(self.exper_num_):
            self.fig = f'{fig_name}_{exper_num + 1}.png'  # figure name

            exper_start_time = time.time()

            print(f'{exper_num + 1}번째 Deep_MoCo end-to-end 실험 진행중입니다 ===========================================================')

            '#1 Sampling'
            Tr_x, Tr_y, Te_x, Te_y = moco.Data_load(self.mj_num, self.s_mi_num, self.w_mi_num)
            query, key = moco.Augmentation(Tr_x[0], Tr_x[1], Tr_x[2], std_ratio=0.2)

            print('Sampling done')

            '#2 Deepsmote - moco 순으로 end to end'
            model_k = copy.deepcopy(Enc)

            moco.Deep_MoCo_end_to_end_(Tr_x,Tr_y,query,key,Enc,Dec,model_k,device,self.K,self.lr,
                                       self.epochs,self.batch_size, self.model_path)

            '#4 Latent plot 저장'
            moco.latent(exper_num, Te_x, Te_y, self.model_path, f'enc_{self.epochs}.pth', self.plt_dir, self.fig)

            '#5 Oversampling - MJ_train 갯수만큼'
            G_x1, G_y1 = moco.Oversamp(Enc, Dec, Tr_x, Tr_y, f'enc_{self.epochs}.pth',
                                       f'dec_{self.epochs}.pth', 900, 5)
            G_x2, G_y2 = moco.Oversamp(Enc, Dec, Tr_x, Tr_y, f'enc_{self.epochs}.pth',
                                       f'dec_{self.epochs}.pth', 800, 5)
            G_x3, G_y3 = moco.Oversamp(Enc, Dec, Tr_x, Tr_y, f'enc_{self.epochs}.pth',
                                       f'dec_{self.epochs}.pth', 800, 5)
            G_x4, G_y4 = moco.Oversamp(Enc, Dec, Tr_x, Tr_y, f'enc_{self.epochs}.pth',
                                       f'dec_{self.epochs}.pth', 800, 5)

            G_x = np.concatenate((G_x1, G_x2, G_x3, G_x4))
            G_y = np.concatenate((G_y1, G_y2, G_y3, G_y4))

            # augmentation
            Sum_Train_x = np.concatenate((Tr_x[0], Tr_x[1], Tr_x[2], G_x))
            Sum_Train_y = np.concatenate((Tr_y[0], Tr_y[1], Tr_y[2], G_y))

            '#6 Classification perform check'
            # Classification용 Data loader
            train_loader, test_loader = Cnn.OneD_Data_loader(Sum_Train_x, Sum_Train_y, Te_x, Te_y, 64, 32, 1)

            # CNN 구조 불러오기
            cnn = Cnn.OneD_CNN_first().to(device)

            # CNN Train ~ eval 까지 한번에
            confusion, precision, recall, f1 = Cnn.train_eval(train_loader, test_loader, cnn, 1e-4, self.cnn_epochs)

            perform = [precision, recall, f1]

            Perform_Result.append(perform)
            Confusion_Result.append(confusion)

            # presicison, recall, f1 저장
        pre_recall_f1_path = os.path.join('C:\\Users\\com\\Desktop\\pytorch\\save_performance\\D_M_ete\\pre_recall_f1',
                                          self.csv_name)
        confusion_path = os.path.join('C:\\Users\\com\\Desktop\\pytorch\\save_performance\\D_M_ete\\confusion',
                                      self.csv_name)

        Perform_Result = np.array(Perform_Result)
        df_1 = pd.DataFrame(Perform_Result)
        df_1.to_csv(pre_recall_f1_path, index=False, header=False)

        # confusion matrix 저장
        Confusion_Result = np.array(Confusion_Result)
        Confusion_Result = Confusion_Result.reshape((-1, 7))
        df_2 = pd.DataFrame(Confusion_Result)
        df_2.to_csv(confusion_path, index=False, header=False)

        total_end_time = time.time() - exper_start_time
        print('1회 실험 소요된 시간 ... : {:.2f}'.format(total_end_time))

# pre trained = MoCo_AE / fine tuning = Deep
class MoCo_AE_Deep_oversamp:
    def __init__(self, exper_num_, mj_num, s_mi_num, w_mi_num, K,
                 moco_batch_size, moco_epochs, moco_lr,
                 deep_batch_size, deep_epochs, deep_lr,
                 cnn_epochs, csv_name):

        self.exper_num_ = exper_num_                            # 전체 실험 횟수
        self.mj_num = mj_num
        self.s_mi_num = s_mi_num
        self.w_mi_num = w_mi_num
        self.K = K                                              # K = queue(dictionary) size
        self.moco_batch_size = moco_batch_size
        self.moco_epochs = moco_epochs
        self.moco_lr = moco_lr
        self.deep_batch_size = deep_batch_size
        self.deep_epochs = deep_epochs
        self.deep_lr = deep_lr
        self.model_path = '/model/save/moco'  # model 상위 경로 / model은 한 폴더 전부 저장
        self.plt_dir = '/plot/moco'  # plot 상위 경로
        self.cnn_epochs = cnn_epochs
        self.csv_name = csv_name

    def Run(self, fig_name):
        Perform_Result = []
        Confusion_Result = []

        Enc = model.Encoder().to(device)
        Dec = model.Decoder().to(device)

        for exper_num in range(self.exper_num_):
            moco_name = f'moco_{exper_num + 1}.pth'
            dec_name = f'dec_{exper_num + 1}.pth'
            self.fig = f'{fig_name}_{exper_num + 1}.png'    # figure name

            exper_start_time = time.time()

            print(f'{exper_num + 1}번째 MoCoAE_DeepSMOTE 실험 진행중입니다 ===========================================================')

            '#1 Sampling'
            Tr_x, Tr_y, Te_x, Te_y = moco.Data_load(self.mj_num, self.s_mi_num, self.w_mi_num)
            query, key = moco.Augmentation(Tr_x[0], Tr_x[1], Tr_x[2], std_ratio=0.3)

            print('Sampling done')

            '#2 MoCo pre-train'
            model_q = model.Encoder().to(device)
            model_k = copy.deepcopy(model_q)

            moco.MoCo_AE(query, key, model_q, model_k, Dec, device, self.K,self.moco_batch_size,
                         self.moco_lr, self.moco_epochs,self.model_path,moco_name,dec_name)

            moco.latent(exper_num, Te_x, Te_y, self.model_path, moco_name, self.plt_dir,f'moco_AE_pre_{exper_num+1}.png')

            '#3 DeepSMOTE(encoder부분만) fine -tuning'
            trained_MoCo_path = os.path.join(self.model_path, moco_name)
            Enc.load_state_dict(torch.load(trained_MoCo_path))

            trained_dec_path = os.path.join(self.model_path, dec_name)
            Dec.load_state_dict(torch.load(trained_dec_path))

            moco.Deep_train(Tr_x, Tr_y, Enc, Dec, self.deep_lr, self.deep_epochs, self.deep_batch_size, self.model_path)

            '#4 Latent plot 저장'
            moco.latent(exper_num, Te_x, Te_y, self.model_path, f'enc_{self.deep_epochs}.pth', self.plt_dir, self.fig)

            '#5 Oversampling - MJ_train 갯수만큼'
            G_x1, G_y1 = moco.Oversamp(Enc, Dec, Tr_x, Tr_y, f'enc_{self.deep_epochs}.pth',
                                       f'dec_{self.deep_epochs}.pth', 900, 5)
            G_x2, G_y2 = moco.Oversamp(Enc, Dec, Tr_x, Tr_y, f'enc_{self.deep_epochs}.pth',
                                       f'dec_{self.deep_epochs}.pth', 800, 5)
            G_x3, G_y3 = moco.Oversamp(Enc, Dec, Tr_x, Tr_y, f'enc_{self.deep_epochs}.pth',
                                       f'dec_{self.deep_epochs}.pth', 800, 5)
            G_x4, G_y4 = moco.Oversamp(Enc, Dec, Tr_x, Tr_y, f'enc_{self.deep_epochs}.pth',
                                       f'dec_{self.deep_epochs}.pth', 800, 5)

            G_x = np.concatenate((G_x1, G_x2, G_x3, G_x4))
            G_y = np.concatenate((G_y1, G_y2, G_y3, G_y4))

            # augmentation
            Sum_Train_x = np.concatenate((Tr_x[0], Tr_x[1], Tr_x[2], G_x))
            Sum_Train_y = np.concatenate((Tr_y[0], Tr_y[1], Tr_y[2], G_y))

            '#6 Classification perform check'
            # Classification용 Data loader
            train_loader, test_loader = Cnn.OneD_Data_loader(Sum_Train_x, Sum_Train_y, Te_x, Te_y, 64, 32, 1)

            # CNN 구조 불러오기
            cnn = Cnn.OneD_CNN_first().to(device)

            # CNN Train ~ eval 까지 한번에
            confusion, precision, recall, f1 = Cnn.train_eval(train_loader, test_loader, cnn, 1e-4, self.cnn_epochs)

            perform = [precision, recall, f1]

            Perform_Result.append(perform)
            Confusion_Result.append(confusion)

            # presicison, recall, f1 저장
        pre_recall_f1_path = os.path.join('C:\\Users\\com\\Desktop\\pytorch\\save_performance\\MoCo_Deep\\pre_recall_f1',
                                          self.csv_name)
        confusion_path = os.path.join('C:\\Users\\com\\Desktop\\pytorch\\save_performance\\MoCo_Deep\\confusion',
                                      self.csv_name)

        Perform_Result = np.array(Perform_Result)
        df_1 = pd.DataFrame(Perform_Result)
        df_1.to_csv(pre_recall_f1_path, index=False, header=False)

        # confusion matrix 저장
        Confusion_Result = np.array(Confusion_Result)
        Confusion_Result = Confusion_Result.reshape((-1, 7))
        df_2 = pd.DataFrame(Confusion_Result)
        df_2.to_csv(confusion_path, index=False, header=False)

        total_end_time = time.time() - exper_start_time
        print('1회 실험 소요된 시간 ... : {:.2f}'.format(total_end_time))

#MoCo_ AE end to end (agumenatation smote 활용)
class MoCo_AE_smote_oversamp:
    def __init__(self, exper_num_, mj_num, s_mi_num, w_mi_num, K,
                 moco_batch_size, moco_epochs, moco_lr,
                 deep_batch_size, deep_epochs, deep_lr,
                 cnn_epochs, csv_name):

        self.exper_num_ = exper_num_                            # 전체 실험 횟수
        self.mj_num = mj_num
        self.s_mi_num = s_mi_num
        self.w_mi_num = w_mi_num
        self.K = K                                              # K = queue(dictionary) size
        self.moco_batch_size = moco_batch_size
        self.moco_epochs = moco_epochs
        self.moco_lr = moco_lr
        self.deep_batch_size = deep_batch_size
        self.deep_epochs = deep_epochs
        self.deep_lr = deep_lr
        self.model_path = '/model/save/moco'  # model 상위 경로 / model은 한 폴더 전부 저장
        self.plt_dir = '/plot/moco'  # plot 상위 경로
        self.cnn_epochs = cnn_epochs
        self.csv_name = csv_name

    def Run(self, fig_name):
        Perform_Result = []
        Confusion_Result = []

        Enc = model.Encoder().to(device)
        Dec = model.Decoder().to(device)

        for exper_num in range(self.exper_num_):
            moco_name = f'moco_{exper_num + 1}.pth'
            dec_name = f'dec_{exper_num + 1}.pth'
            self.fig = f'{fig_name}_{exper_num + 1}.png'    # figure name

            exper_start_time = time.time()

            print(f'{exper_num + 1}번째 MoCoAE_DeepSMOTE 실험 진행중입니다 ===========================================================')

            '#1 Sampling'
            moco_tr_x,moco_tr_y,Tr_x, Tr_y, Te_x, Te_y = moco.Data_load_2(self.mj_num, self.s_mi_num, self.w_mi_num)
            query, key = moco.Aug_smote(moco_tr_x,moco_tr_y)
            print('Sampling done')

            '#2 MoCo pre-train'
            model_q = model.Encoder().to(device)
            model_k = copy.deepcopy(model_q)

            moco.MoCo_AE(query, key, model_q, model_k, Dec, device, self.K,
                         self.moco_batch_size, self.moco_lr, self.moco_epochs,self.model_path,moco_name,dec_name)

            moco.latent(exper_num, Te_x, Te_y, self.model_path, moco_name, self.plt_dir,f'moco_AE_pre_{exper_num+1}.png')

            # '#3 DeepSMOTE(encoder부분만) fine -tuning'
            # trained_MoCo_path = os.path.join(self.model_path, moco_name)
            # Enc.load_state_dict(torch.load(trained_MoCo_path))
            #
            # trained_dec_path = os.path.join(self.model_path, dec_name)
            # Dec.load_state_dict(torch.load(trained_dec_path))
            #
            # moco.Deep_train(Tr_x, Tr_y, Enc, Dec, self.deep_lr, self.deep_epochs, self.deep_batch_size, self.model_path)

            '#4 latent plot 저장'
            # moco.latent(exper_num, Te_x, Te_y, self.model_path, f'enc_{self.deep_epochs}.pth', self.plt_dir, self.fig)

            '#5 Oversampling - MJ_train 갯수만큼'
            G_x1, G_y1 = moco.Oversamp(Enc, Dec, Tr_x, Tr_y, moco_name, dec_name, 900, 5)
            G_x2, G_y2 = moco.Oversamp(Enc, Dec, Tr_x, Tr_y, moco_name, dec_name, 800, 5)
            G_x3, G_y3 = moco.Oversamp(Enc, Dec, Tr_x, Tr_y, moco_name, dec_name, 800, 5)
            G_x4, G_y4 = moco.Oversamp(Enc, Dec, Tr_x, Tr_y, moco_name, dec_name, 800, 5)

            G_x = np.concatenate((G_x1, G_x2, G_x3, G_x4))
            G_y = np.concatenate((G_y1, G_y2, G_y3, G_y4))

            # augmentation
            Sum_Train_x = np.concatenate((Tr_x[0], Tr_x[1], Tr_x[2], G_x))
            Sum_Train_y = np.concatenate((Tr_y[0], Tr_y[1], Tr_y[2], G_y))

            '#6 Classification perform check'
            # Classification용 Data loader
            train_loader, test_loader = Cnn.OneD_Data_loader(Sum_Train_x, Sum_Train_y, Te_x, Te_y, 64, 32, 1)

            # CNN 구조 불러오기
            cnn = Cnn.OneD_CNN_first().to(device)

            # CNN Train ~ eval 까지 한번에
            confusion, precision, recall, f1 = Cnn.train_eval(train_loader, test_loader, cnn, 1e-4, self.cnn_epochs)

            perform = [precision, recall, f1]

            Perform_Result.append(perform)
            Confusion_Result.append(confusion)

            # presicison, recall, f1 저장
        pre_recall_f1_path = os.path.join('C:\\Users\\com\\Desktop\\pytorch\\save_performance\\MoCo_Deep\\pre_recall_f1',
                                          self.csv_name)
        confusion_path = os.path.join('C:\\Users\\com\\Desktop\\pytorch\\save_performance\\MoCo_Deep\\confusion',
                                      self.csv_name)

        Perform_Result = np.array(Perform_Result)
        df_1 = pd.DataFrame(Perform_Result)
        df_1.to_csv(pre_recall_f1_path, index=False, header=False)

        # confusion matrix 저장
        Confusion_Result = np.array(Confusion_Result)
        Confusion_Result = Confusion_Result.reshape((-1, 7))
        df_2 = pd.DataFrame(Confusion_Result)
        df_2.to_csv(confusion_path, index=False, header=False)

        total_end_time = time.time() - exper_start_time
        print('1회 실험 소요된 시간 ... : {:.2f}'.format(total_end_time))


#pre trained = moco / fine tuning = deep
class MoCo_Deep_oversamp_bal:
    def __init__(self, exper_num_, mj_num, s_mi_num, w_mi_num, K,
                 moco_batch_size, moco_epochs, moco_lr,
                 deep_batch_size, deep_epochs, deep_lr,
                 cnn_epochs, csv_name):
        self.exper_num_ = exper_num_  # 전체 실험 횟수
        self.mj_num = mj_num
        self.s_mi_num = s_mi_num
        self.w_mi_num = w_mi_num
        self.K = K  # K = queue(dictionary) size
        self.deep_batch_size = deep_batch_size
        self.deep_epochs = deep_epochs
        self.deep_lr = deep_lr
        self.moco_batch_size = moco_batch_size
        self.moco_epochs = moco_epochs
        self.moco_lr = moco_lr
        self.model_path = '/model/save/moco'  # model 상위 경로 / model은 한 폴더 전부 저장
        self.plt_dir = '/plot/moco'  # plot 상위 경로
        self.cnn_epochs = cnn_epochs
        self.csv_name = csv_name

    def Run(self, model_name, fig_name):
        Perform_Result = []
        Confusion_Result = []

        Enc = model.Encoder().to(device)
        Dec = model.Decoder().to(device)

        for exper_num in range(self.exper_num_):
            self.moco = f'{model_name}_{exper_num + 1}.pth'  # model name
            self.fig = f'{fig_name}_{exper_num + 1}.png'  # figure name

            exper_start_time = time.time()

            print(f'{exper_num + 1}번째 MoCo_DeepSMOTE 실험 진행중입니다 ===========================================================')

            '#1 Sampling'
            Moco_Tr_x, Tr_x, Tr_y, Te_x, Te_y = moco.Data_load_2(self.mj_num, self.s_mi_num, self.w_mi_num)
            query, key = moco.Augmentation(Moco_Tr_x[0], Moco_Tr_x[1], Moco_Tr_x[2], std_ratio=0.3)

            print('Sampling done')

            '#2 MoCo pre-train'
            model_q = model.Encoder().to(device)
            model_k = copy.deepcopy(model_q)

            moco.MoCo_train_2(query, key, model_q, model_k, device, self.K,
                              self.moco_batch_size, self.moco_lr, self.moco_epochs, self.model_dir, self.moco,
                              temp=0.07)  # self.model = model_name

            '#3 DeepSMOTE(encoder부분만) fine -tuning'
            trained_MoCo_path = os.path.join(self.model_dir, self.moco)
            Enc.load_state_dict(torch.load(trained_MoCo_path))

            moco.Deep_train(Tr_x, Tr_y, Enc, Dec, self.deep_lr, self.deep_epochs, self.deep_batch_size, self.model_dir)

            '#4 latent plot 저장'
            moco.latent(exper_num, Te_x, Te_y, self.model_dir, f'enc_{self.deep_epochs}.pth', self.plt_dir, self.fig)

            '#5 Oversampling - MJ_train 갯수만큼'
            G_x1, G_y1 = moco.Oversamp(Enc, Dec, Tr_x, Tr_y, f'enc_{self.deep_epochs}.pth',
                                       f'dec_{self.deep_epochs}.pth', 900, 5)
            G_x2, G_y2 = moco.Oversamp(Enc, Dec, Tr_x, Tr_y, f'enc_{self.deep_epochs}.pth',
                                       f'dec_{self.deep_epochs}.pth', 800, 5)
            G_x3, G_y3 = moco.Oversamp(Enc, Dec, Tr_x, Tr_y, f'enc_{self.deep_epochs}.pth',
                                       f'dec_{self.deep_epochs}.pth', 800, 5)
            G_x4, G_y4 = moco.Oversamp(Enc, Dec, Tr_x, Tr_y, f'enc_{self.deep_epochs}.pth',
                                       f'dec_{self.deep_epochs}.pth', 800, 5)

            G_x = np.concatenate((G_x1, G_x2, G_x3, G_x4))
            G_y = np.concatenate((G_y1, G_y2, G_y3, G_y4))

            # augmentation
            Sum_Train_x = np.concatenate((Tr_x[0], Tr_x[1], Tr_x[2], G_x))
            Sum_Train_y = np.concatenate((Tr_y[0], Tr_y[1], Tr_y[2], G_y))

            '#6 Classification perform check'
            # Classification용 Data loader
            train_loader, test_loader = Cnn.OneD_Data_loader(Sum_Train_x, Sum_Train_y, Te_x, Te_y, 64, 32, 1)

            # CNN 구조 불러오기
            cnn = Cnn.OneD_CNN_first().to(device)

            # CNN Train ~ eval 까지 한번에
            confusion, precision, recall, f1 = Cnn.train_eval(train_loader, test_loader, cnn, 1e-4, self.cnn_epochs)

            perform = [precision, recall, f1]

            Perform_Result.append(perform)
            Confusion_Result.append(confusion)

            # presicison, recall, f1 저장
        pre_recall_f1_path = os.path.join('C:\\Users\\com\\Desktop\\pytorch\\save_performance\\MoCo_Deep\\pre_recall_f1',
                                          self.csv_name)
        confusion_path = os.path.join('C:\\Users\\com\\Desktop\\pytorch\\save_performance\\MoCo_Deep\\confusion',
                                      self.csv_name)

        Perform_Result = np.array(Perform_Result)
        df_1 = pd.DataFrame(Perform_Result)
        df_1.to_csv(pre_recall_f1_path, index=False, header=False)

        # confusion matrix 저장
        Confusion_Result = np.array(Confusion_Result)
        Confusion_Result = Confusion_Result.reshape((-1, 7))
        df_2 = pd.DataFrame(Confusion_Result)
        df_2.to_csv(confusion_path, index=False, header=False)

        total_end_time = time.time() - exper_start_time
        print('1회 실험 소요된 시간 ... : {:.2f}'.format(total_end_time))

class MoCo_Deep_oversamp_1:
    def __init__(self, exper_num_, mj_num, s_mi_num, w_mi_num, K,
                 moco_batch_size, moco_epochs, moco_lr,
                 deep_batch_size, deep_epochs, deep_lr,
                 cnn_epochs, csv_name):
        self.exper_num_ = exper_num_  # 전체 실험 횟수
        self.mj_num = mj_num
        self.s_mi_num = s_mi_num
        self.w_mi_num = w_mi_num
        self.K = K  # K = queue(dictionary) size
        self.deep_batch_size = deep_batch_size
        self.deep_epochs = deep_epochs
        self.deep_lr = deep_lr
        self.moco_batch_size = moco_batch_size
        self.moco_epochs = moco_epochs
        self.moco_lr = moco_lr
        self.model_dir = '/model/save/moco'  # model 상위 경로 / model은 한 폴더 전부 저장
        self.plt_dir = '/plot/moco'  # plot 상위 경로
        self.cnn_epochs = cnn_epochs
        self.csv_name = csv_name

    def Run(self, model_name, fig_name):
        Perform_Result = []
        Confusion_Result = []

        Enc = model.Encoder().to(device)
        Dec = model.Decoder().to(device)

        for exper_num in range(self.exper_num_):
            self.moco = f'{model_name}_{exper_num + 1}.pth'  # model name
            self.fig = f'{fig_name}_{exper_num + 1}.png'  # figure name

            exper_start_time = time.time()

            print(f'{exper_num + 1}번째 MoCo_DeepSMOTE 실험 진행중입니다 ===========================================================')

            '#1 Sampling'
            Tr_x, Tr_y, Te_x, Te_y = moco.Data_load(self.mj_num, self.s_mi_num, self.w_mi_num)
            query, key = moco.Augmentation(Tr_x[0], Tr_x[1], Tr_x[2], std_ratio=0.3)

            print('Sampling done')

            '#2 MoCo pre-train'
            model_q = model.Encoder().to(device)
            model_k = copy.deepcopy(model_q)

            moco.MoCo_train_2(query, key, model_q, model_k, device, self.K,self.moco_batch_size,
                              self.moco_lr, self.moco_epochs, self.model_dir, self.moco)  # self.model = model_name

            moco.latent(exper_num, Te_x, Te_y, self.model_dir, self.moco, self.plt_dir, f'moco_pre.png')

            '#3 DeepSMOTE(encoder부분만) fine -tuning'
            trained_MoCo_path = os.path.join(self.model_dir, self.moco)
            Enc.load_state_dict(torch.load(trained_MoCo_path))

            moco.Deep_train(Tr_x, Tr_y, Enc, Dec, self.deep_lr, self.deep_epochs, self.deep_batch_size, self.model_dir)

            '#4 latent plot 저장'
            moco.latent(exper_num, Te_x, Te_y, self.model_dir, f'enc_{self.deep_epochs}.pth', self.plt_dir, self.fig)

            '#5 Oversampling - MJ_train 갯수만큼'
            G_x1, G_y1 = moco.Oversamp(Enc, Dec, Tr_x, Tr_y, f'enc_{self.deep_epochs}.pth',
                                       f'dec_{self.deep_epochs}.pth', 900, 5)
            G_x2, G_y2 = moco.Oversamp(Enc, Dec, Tr_x, Tr_y, f'enc_{self.deep_epochs}.pth',
                                       f'dec_{self.deep_epochs}.pth', 800, 5)
            G_x3, G_y3 = moco.Oversamp(Enc, Dec, Tr_x, Tr_y, f'enc_{self.deep_epochs}.pth',
                                       f'dec_{self.deep_epochs}.pth', 800, 5)
            G_x4, G_y4 = moco.Oversamp(Enc, Dec, Tr_x, Tr_y, f'enc_{self.deep_epochs}.pth',
                                       f'dec_{self.deep_epochs}.pth', 800, 5)

            G_x = np.concatenate((G_x1, G_x2, G_x3, G_x4))
            G_y = np.concatenate((G_y1, G_y2, G_y3, G_y4))

            # augmentation
            Sum_Train_x = np.concatenate((Tr_x[0], Tr_x[1], Tr_x[2], G_x))
            Sum_Train_y = np.concatenate((Tr_y[0], Tr_y[1], Tr_y[2], G_y))

            '#6 Classification perform check'
            # Classification용 Data loader
            train_loader, test_loader = Cnn.OneD_Data_loader(Sum_Train_x, Sum_Train_y, Te_x, Te_y, 64, 32, 1)

            # CNN 구조 불러오기
            cnn = Cnn.OneD_CNN_first().to(device)

            # CNN Train ~ eval 까지 한번에
            confusion, precision, recall, f1 = Cnn.train_eval(train_loader, test_loader, cnn, 1e-4, self.cnn_epochs)

            perform = [precision, recall, f1]

            Perform_Result.append(perform)
            Confusion_Result.append(confusion)

            # presicison, recall, f1 저장
        pre_recall_f1_path = os.path.join('C:\\Users\\com\\Desktop\\pytorch\\save_performance\\MoCo_Deep\\pre_recall_f1',
                                          self.csv_name)
        confusion_path = os.path.join('C:\\Users\\com\\Desktop\\pytorch\\save_performance\\MoCo_Deep\\confusion',
                                      self.csv_name)

        Perform_Result = np.array(Perform_Result)
        df_1 = pd.DataFrame(Perform_Result)
        df_1.to_csv(pre_recall_f1_path, index=False, header=False)

        # confusion matrix 저장
        Confusion_Result = np.array(Confusion_Result)
        Confusion_Result = Confusion_Result.reshape((-1, 7))
        df_2 = pd.DataFrame(Confusion_Result)
        df_2.to_csv(confusion_path, index=False, header=False)

        total_end_time = time.time() - exper_start_time
        print('1회 실험 소요된 시간 ... : {:.2f}'.format(total_end_time))

#cov 0 layer freeze
class MoCo_Deep_oversamp_2:
    def __init__(self, exper_num_, mj_num, s_mi_num, w_mi_num, K,
                 moco_batch_size, moco_epochs, moco_lr,
                 deep_batch_size, deep_epochs, deep_lr,
                 cnn_epochs, csv_name):
        self.exper_num_ = exper_num_  # 전체 실험 횟수
        self.mj_num = mj_num
        self.s_mi_num = s_mi_num
        self.w_mi_num = w_mi_num
        self.K = K  # K = queue(dictionary) size
        self.deep_batch_size = deep_batch_size
        self.deep_epochs = deep_epochs
        self.deep_lr = deep_lr
        self.moco_batch_size = moco_batch_size
        self.moco_epochs = moco_epochs
        self.moco_lr = moco_lr
        self.model_dir = '/model/save/moco'  # model 상위 경로 / model은 한 폴더 전부 저장
        self.plt_dir = '/plot/moco'  # plot 상위 경로
        self.cnn_epochs = cnn_epochs
        self.csv_name = csv_name

    def Run(self, model_name, fig_name):
        Perform_Result = []
        Confusion_Result = []

        Enc = model.Encoder().to(device)
        Dec = model.Decoder().to(device)

        for exper_num in range(self.exper_num_):
            self.moco = f'{model_name}_{exper_num + 1}.pth'  # model name
            self.fig = f'{fig_name}_{exper_num + 1}.png'  # figure name

            exper_start_time = time.time()

            print(f'{exper_num + 1}번째 MoCo_DeepSMOTE 실험 진행중입니다 ===========================================================')

            '#1 Sampling'
            Tr_x, Tr_y, Te_x, Te_y = moco.Data_load(self.mj_num, self.s_mi_num, self.w_mi_num)
            query, key = moco.Augmentation(Tr_x[0], Tr_x[1], Tr_x[2], std_ratio=0.2)

            print('Sampling done')

            '#2 MoCo pre-train'
            model_q = model.Encoder().to(device)
            model_k = copy.deepcopy(model_q)

            moco.MoCo_train_2(query, key, model_q, model_k, device, self.K,
                              self.moco_batch_size, self.moco_lr, self.moco_epochs, self.model_dir, self.moco,
                              temp=0.07)  # self.model = model_name

            '#3 DeepSMOTE(encoder부분만) fine -tuning'
            trained_MoCo_path = os.path.join(self.model_dir, self.moco)
            Enc.load_state_dict(torch.load(trained_MoCo_path))

            #일부 layer 파라미터 고정
            for name, param in Enc.named_parameters():
                if name in ['features.0.weight']:
                    param.requires_grad = False

            moco.Deep_train(Tr_x, Tr_y, Enc, Dec, self.deep_lr, self.deep_epochs, self.deep_batch_size, self.model_dir)

            '#4 latent plot 저장'
            moco.latent(exper_num, Te_x, Te_y, self.model_dir, f'enc_{self.deep_epochs}.pth', self.plt_dir, self.fig)

            '#5 Oversampling - MJ_train 갯수만큼'
            G_x1, G_y1 = moco.Oversamp(Enc, Dec, Tr_x, Tr_y, f'enc_{self.deep_epochs}.pth',
                                       f'dec_{self.deep_epochs}.pth', 900, 5)
            G_x2, G_y2 = moco.Oversamp(Enc, Dec, Tr_x, Tr_y, f'enc_{self.deep_epochs}.pth',
                                       f'dec_{self.deep_epochs}.pth', 800, 5)
            G_x3, G_y3 = moco.Oversamp(Enc, Dec, Tr_x, Tr_y, f'enc_{self.deep_epochs}.pth',
                                       f'dec_{self.deep_epochs}.pth', 800, 5)
            G_x4, G_y4 = moco.Oversamp(Enc, Dec, Tr_x, Tr_y, f'enc_{self.deep_epochs}.pth',
                                       f'dec_{self.deep_epochs}.pth', 800, 5)

            G_x = np.concatenate((G_x1, G_x2, G_x3, G_x4))
            G_y = np.concatenate((G_y1, G_y2, G_y3, G_y4))

            # augmentation
            Sum_Train_x = np.concatenate((Tr_x[0], Tr_x[1], Tr_x[2], G_x))
            Sum_Train_y = np.concatenate((Tr_y[0], Tr_y[1], Tr_y[2], G_y))

            '#6 Classification perform check'
            # Classification용 Data loader
            train_loader, test_loader = Cnn.OneD_Data_loader(Sum_Train_x, Sum_Train_y, Te_x, Te_y, 64, 32, 1)

            # CNN 구조 불러오기
            cnn = Cnn.OneD_CNN_first().to(device)

            # CNN Train ~ eval 까지 한번에
            confusion, precision, recall, f1 = Cnn.train_eval(train_loader, test_loader, cnn, 1e-4, self.cnn_epochs)

            perform = [precision, recall, f1]

            Perform_Result.append(perform)
            Confusion_Result.append(confusion)

            # presicison, recall, f1 저장
        pre_recall_f1_path = os.path.join('C:\\Users\\com\\Desktop\\pytorch\\save_performance\\MoCo_Deep\\pre_recall_f1',
                                          self.csv_name)
        confusion_path = os.path.join('C:\\Users\\com\\Desktop\\pytorch\\save_performance\\MoCo_Deep\\confusion',
                                      self.csv_name)

        Perform_Result = np.array(Perform_Result)
        df_1 = pd.DataFrame(Perform_Result)
        df_1.to_csv(pre_recall_f1_path, index=False, header=False)

        # confusion matrix 저장
        Confusion_Result = np.array(Confusion_Result)
        Confusion_Result = Confusion_Result.reshape((-1, 7))
        df_2 = pd.DataFrame(Confusion_Result)
        df_2.to_csv(confusion_path, index=False, header=False)

        total_end_time = time.time() - exper_start_time
        print('1회 실험 소요된 시간 ... : {:.2f}'.format(total_end_time))

#deepsmote에서 shuffle recon만
class MoCo_Deep_shuffle_oversamp_1:
    def __init__(self, exper_num_, mj_num, s_mi_num, w_mi_num, K,
                 moco_batch_size, moco_epochs, moco_lr,
                 deep_batch_size, deep_epochs, deep_lr,
                 cnn_epochs, csv_name):
        self.exper_num_ = exper_num_  # 전체 실험 횟수
        self.mj_num = mj_num
        self.s_mi_num = s_mi_num
        self.w_mi_num = w_mi_num
        self.K = K  # K = queue(dictionary) size
        self.deep_batch_size = deep_batch_size
        self.deep_epochs = deep_epochs
        self.deep_lr = deep_lr
        self.moco_batch_size = moco_batch_size
        self.moco_epochs = moco_epochs
        self.moco_lr = moco_lr
        self.model_dir = '/model/save/moco'  # model 상위 경로 / model은 한 폴더 전부 저장
        self.plt_dir = '/plot/moco'  # plot 상위 경로
        self.cnn_epochs = cnn_epochs
        self.csv_name = csv_name

    def Run(self, model_name, fig_name):
        Perform_Result = []
        Confusion_Result = []

        Enc = model.Encoder().to(device)
        Dec = model.Decoder().to(device)

        for exper_num in range(self.exper_num_):
            self.moco = f'{model_name}_{exper_num + 1}.pth'  # model name
            self.fig = f'{fig_name}_{exper_num + 1}.png'  # figure name

            exper_start_time = time.time()

            print(f'{exper_num + 1}번째 MoCo_DeepSMOTE 실험 진행중입니다 ===========================================================')

            '#1 Sampling'
            Tr_x, Tr_y, Te_x, Te_y = moco.Data_load(self.mj_num, self.s_mi_num, self.w_mi_num)
            query, key = moco.Augmentation(Tr_x[0], Tr_x[1], Tr_x[2], std_ratio=0.2)

            print('Sampling done')

            '#2 MoCo pre-train'
            model_q = model.Encoder().to(device)
            model_k = copy.deepcopy(model_q)

            moco.MoCo_train_2(query, key, model_q, model_k, device, self.K,
                              self.moco_batch_size, self.moco_lr, self.moco_epochs, self.model_dir, self.moco,
                              temp=0.07)  # self.model = model_name

            '#3 DeepSMOTE(encoder부분만) fine -tuning'
            trained_MoCo_path = os.path.join(self.model_dir, self.moco)
            Enc.load_state_dict(torch.load(trained_MoCo_path))

            moco.Deep_train_2(Tr_x, Tr_y, Enc, Dec, self.deep_lr, self.deep_epochs, self.deep_batch_size, self.model_dir)

            '#4 latent plot 저장'
            moco.latent(exper_num, Te_x, Te_y, self.model_dir, f'enc_{self.deep_epochs}.pth', self.plt_dir, self.fig)

            '#5 Oversampling - MJ_train 갯수만큼'
            G_x1, G_y1 = moco.Oversamp(Enc, Dec, Tr_x, Tr_y, f'enc_{self.deep_epochs}.pth',
                                       f'dec_{self.deep_epochs}.pth', 900, 5)
            G_x2, G_y2 = moco.Oversamp(Enc, Dec, Tr_x, Tr_y, f'enc_{self.deep_epochs}.pth',
                                       f'dec_{self.deep_epochs}.pth', 800, 5)
            G_x3, G_y3 = moco.Oversamp(Enc, Dec, Tr_x, Tr_y, f'enc_{self.deep_epochs}.pth',
                                       f'dec_{self.deep_epochs}.pth', 800, 5)
            G_x4, G_y4 = moco.Oversamp(Enc, Dec, Tr_x, Tr_y, f'enc_{self.deep_epochs}.pth',
                                       f'dec_{self.deep_epochs}.pth', 800, 5)

            G_x = np.concatenate((G_x1, G_x2, G_x3, G_x4))
            G_y = np.concatenate((G_y1, G_y2, G_y3, G_y4))

            # augmentation
            Sum_Train_x = np.concatenate((Tr_x[0], Tr_x[1], Tr_x[2], G_x))
            Sum_Train_y = np.concatenate((Tr_y[0], Tr_y[1], Tr_y[2], G_y))

            '#6 Classification perform check'
            # Classification용 Data loader
            train_loader, test_loader = Cnn.OneD_Data_loader(Sum_Train_x, Sum_Train_y, Te_x, Te_y, 64, 32, 1)

            # CNN 구조 불러오기
            cnn = Cnn.OneD_CNN_first().to(device)

            # CNN Train ~ eval 까지 한번에
            confusion, precision, recall, f1 = Cnn.train_eval(train_loader, test_loader, cnn, 1e-4, self.cnn_epochs)

            perform = [precision, recall, f1]

            Perform_Result.append(perform)
            Confusion_Result.append(confusion)

            # presicison, recall, f1 저장
        pre_recall_f1_path = os.path.join('C:\\Users\\com\\Desktop\\pytorch\\save_performance\\MoCo_Deep\\pre_recall_f1',
                                          self.csv_name)
        confusion_path = os.path.join('C:\\Users\\com\\Desktop\\pytorch\\save_performance\\MoCo_Deep\\confusion',
                                      self.csv_name)

        Perform_Result = np.array(Perform_Result)
        df_1 = pd.DataFrame(Perform_Result)
        df_1.to_csv(pre_recall_f1_path, index=False, header=False)

        # confusion matrix 저장
        Confusion_Result = np.array(Confusion_Result)
        Confusion_Result = Confusion_Result.reshape((-1, 7))
        df_2 = pd.DataFrame(Confusion_Result)
        df_2.to_csv(confusion_path, index=False, header=False)

        total_end_time = time.time() - exper_start_time
        print('1회 실험 소요된 시간 ... : {:.2f}'.format(total_end_time))

class Deep_MoCo_oversamp:
    def __init__(self, exper_num_, mj_num, s_mi_num, w_mi_num, K,
                 moco_batch_size, moco_epochs, moco_lr,
                 deep_batch_size, deep_epochs, deep_lr,
                 cnn_epochs, csv_name):
        self.exper_num_ = exper_num_  # 전체 실험 횟수
        self.mj_num = mj_num
        self.s_mi_num = s_mi_num
        self.w_mi_num = w_mi_num
        self.K = K  # K = queue(dictionary) size
        self.deep_batch_size = deep_batch_size
        self.deep_epochs = deep_epochs
        self.deep_lr = deep_lr
        self.moco_batch_size = moco_batch_size
        self.moco_epochs = moco_epochs
        self.moco_lr = moco_lr
        self.model_dir = '/model/save/moco'  # model 상위 경로 / model은 한 폴더 전부 저장
        self.plt_dir = '/plot/moco'  # plot 상위 경로
        self.cnn_epochs = cnn_epochs
        self.csv_name = csv_name

    def Run(self, model_name, fig_name):
        Perform_Result = []
        Confusion_Result = []

        Enc = model.Encoder().to(device)
        Dec = model.Decoder().to(device)

        for exper_num in range(self.exper_num_):
            self.moco = f'{model_name}_{exper_num + 1}.pth'  # model name
            self.fig = f'{fig_name}_{exper_num + 1}.png'  # figure name

            exper_start_time = time.time()

            print(f'{exper_num + 1}번째 DeepSMOTE_MoCo 실험 진행중입니다 ===========================================================')

            '#1 Sampling'
            Tr_x, Tr_y, Te_x, Te_y = moco.Data_load(self.mj_num, self.s_mi_num, self.w_mi_num)
            query, key = moco.Augmentation(Tr_x[0], Tr_x[1], Tr_x[2], std_ratio=0.2)

            print('Sampling done')

            '#2 DeepSMOTE pre-train'
            moco.Deep_train(Tr_x, Tr_y, Enc, Dec, self.deep_lr, self.deep_epochs, self.deep_batch_size, self.model_dir)

            '#3 MoCo(encoder부분만) fine-tuning'
            model_q = model.Encoder().to(device)
            model_k = copy.deepcopy(model_q)

            trained_deep_path = os.path.join(self.model_dir, f'enc_{self.deep_epochs}.pth')
            model_q.load_state_dict(torch.load(trained_deep_path))

            moco.MoCo_train_2(query, key, model_q, model_k, device, self.K,
                              self.moco_batch_size, self.moco_lr, self.moco_epochs, self.model_dir, self.moco,
                              temp=0.07)  # self.model = model_name


            '#4 latent plot 저장'
            moco.latent(exper_num, Te_x, Te_y, self.model_dir, self.moco, self.plt_dir, self.fig)

            '#5 Oversampling - MJ_train 갯수만큼'
            G_x1, G_y1 = moco.Oversamp(Enc, Dec, Tr_x, Tr_y, self.moco, f'dec_{self.deep_epochs}.pth', 900, 5)
            G_x2, G_y2 = moco.Oversamp(Enc, Dec, Tr_x, Tr_y, self.moco, f'dec_{self.deep_epochs}.pth', 800, 5)
            G_x3, G_y3 = moco.Oversamp(Enc, Dec, Tr_x, Tr_y, self.moco, f'dec_{self.deep_epochs}.pth', 800, 5)
            G_x4, G_y4 = moco.Oversamp(Enc, Dec, Tr_x, Tr_y, self.moco, f'dec_{self.deep_epochs}.pth', 800, 5)

            G_x = np.concatenate((G_x1, G_x2, G_x3, G_x4))
            G_y = np.concatenate((G_y1, G_y2, G_y3, G_y4))

            # augmentation
            Sum_Train_x = np.concatenate((Tr_x[0], Tr_x[1], Tr_x[2], G_x))
            Sum_Train_y = np.concatenate((Tr_y[0], Tr_y[1], Tr_y[2], G_y))

            '#6 Classification perform check'
            # Classification용 Data loader
            train_loader, test_loader = Cnn.OneD_Data_loader(Sum_Train_x, Sum_Train_y, Te_x, Te_y, 64, 32, 1)

            # CNN 구조 불러오기
            cnn = Cnn.OneD_CNN_first().to(device)

            # CNN Train ~ eval 까지 한번에
            confusion, precision, recall, f1 = Cnn.train_eval(train_loader, test_loader, cnn, 1e-4, self.cnn_epochs)

            perform = [precision, recall, f1]

            Perform_Result.append(perform)
            Confusion_Result.append(confusion)

            # presicison, recall, f1 저장
        pre_recall_f1_path = os.path.join('C:\\Users\\com\\Desktop\\pytorch\\save_performance\\MoCo_Deep\\pre_recall_f1',
                                          self.csv_name)
        confusion_path = os.path.join('C:\\Users\\com\\Desktop\\pytorch\\save_performance\\MoCo_Deep\\confusion',
                                      self.csv_name)

        Perform_Result = np.array(Perform_Result)
        df_1 = pd.DataFrame(Perform_Result)
        df_1.to_csv(pre_recall_f1_path, index=False, header=False)

        # confusion matrix 저장
        Confusion_Result = np.array(Confusion_Result)
        Confusion_Result = Confusion_Result.reshape((-1, 7))
        df_2 = pd.DataFrame(Confusion_Result)
        df_2.to_csv(confusion_path, index=False, header=False)

        total_end_time = time.time() - exper_start_time
        print('1회 실험 소요된 시간 ... : {:.2f}'.format(total_end_time))

class MoCo_AE_oversamp_1:
    def __init__(self, exper_num_, mj_num, s_mi_num, w_mi_num,K,
                 moco_batch_size, moco_epochs, moco_lr,
                 ae_batch_size, ae_epochs, ae_lr,
                 cnn_epochs, csv_name):

        self.exper_num_ = exper_num_                                                # 전체 실험 횟수
        self.mj_num = mj_num
        self.s_mi_num = s_mi_num
        self.w_mi_num = w_mi_num
        self.K = K                                                                  # K = queue(dictionary) size
        self.ae_batch_size = ae_batch_size
        self.ae_epochs = ae_epochs
        self.ae_lr = ae_lr
        self.moco_batch_size = moco_batch_size
        self.moco_epochs = moco_epochs
        self.moco_lr = moco_lr
        self.model_dir = '/model/save/moco'  # model 상위 경로 / model은 한 폴더 전부 저장
        self.plt_dir = '/plot/moco'  # plot 상위 경로
        self.cnn_epochs = cnn_epochs
        self.csv_name = csv_name

    def Run(self,model_name,fig_name):

        Perform_Result = []
        Confusion_Result = []

        Enc = model.Encoder().to(device)
        Dec = model.Decoder().to(device)

        for exper_num in range(self.exper_num_):

            self.moco = f'{model_name}_{exper_num+1}.pth'                            # model name
            self.fig = f'{fig_name}_{exper_num+1}.png'                               # figure name

            exper_start_time = time.time()

            print(f'{exper_num+1}번째 MoCo_AE 실험 진행중입니다 ===========================================================')

            '#1 Sampling'
            Tr_x, Tr_y, Te_x, Te_y = moco.Data_load(self.mj_num, self.s_mi_num, self.w_mi_num)
            query, key = moco.Augmentation(Tr_x[0], Tr_x[1], Tr_x[2], std_ratio=0.2)

            print('Sampling done')

            '#2 MoCo pre-train'
            model_q = model.Encoder().to(device)
            model_k = copy.deepcopy(model_q)

            moco.MoCo_train_2(query,key,model_q,model_k,device,self.K,
                              self.moco_batch_size,self.moco_lr,self.moco_epochs,self.model_dir,self.moco,temp=0.07)    #self.model = model_name


            '#3 AE(encoder부분만) fine -tuning'
            trained_MoCo_path = os.path.join(self.model_dir,self.moco)
            Enc.load_state_dict(torch.load(trained_MoCo_path))
            moco.AE_train(Enc,Dec,device,Tr_x,self.ae_lr,self.ae_batch_size,self.ae_epochs)

            '#4 latent plot 저장'
            moco.latent(exper_num, Te_x, Te_y, self.model_dir, f'enc_{self.ae_epochs}.pth', self.plt_dir, self.fig)

            '#5 Oversampling - MJ_train 갯수만큼'
            G_x1, G_y1 = moco.Oversamp(Enc, Dec, Tr_x, Tr_y, f'enc_{self.ae_epochs}.pth', f'dec_{self.ae_epochs}.pth', 900, 5)
            G_x2, G_y2 = moco.Oversamp(Enc, Dec, Tr_x, Tr_y, f'enc_{self.ae_epochs}.pth', f'dec_{self.ae_epochs}.pth', 800, 5)
            G_x3, G_y3 = moco.Oversamp(Enc, Dec, Tr_x, Tr_y, f'enc_{self.ae_epochs}.pth', f'dec_{self.ae_epochs}.pth', 800, 5)
            G_x4, G_y4 = moco.Oversamp(Enc, Dec, Tr_x, Tr_y, f'enc_{self.ae_epochs}.pth', f'dec_{self.ae_epochs}.pth', 800, 5)

            G_x = np.concatenate((G_x1, G_x2, G_x3, G_x4))
            G_y = np.concatenate((G_y1, G_y2, G_y3, G_y4))

            # augmentation
            Sum_Train_x = np.concatenate((Tr_x[0], Tr_x[1], Tr_x[2], G_x))
            Sum_Train_y = np.concatenate((Tr_y[0], Tr_y[1], Tr_y[2], G_y))

            '#6 Classification perform check'
            # Classification용 Data loader
            train_loader, test_loader = Cnn.OneD_Data_loader(Sum_Train_x, Sum_Train_y, Te_x, Te_y, 64, 32, 1)

            # CNN 구조 불러오기
            cnn = Cnn.OneD_CNN_first().to(device)

            # CNN Train ~ eval 까지 한번에
            confusion, precision, recall, f1 = Cnn.train_eval(train_loader, test_loader, cnn, 1e-4, self.cnn_epochs)

            perform = [precision, recall, f1]

            Perform_Result.append(perform)
            Confusion_Result.append(confusion)

            # presicison, recall, f1 저장
        pre_recall_f1_path = os.path.join('C:\\Users\\com\\Desktop\\pytorch\\save_performance\\MoCo_AE\\pre_recall_f1',self.csv_name)
        confusion_path = os.path.join('C:\\Users\\com\\Desktop\\pytorch\\save_performance\\MoCo_AE\\confusion',self.csv_name)

        Perform_Result = np.array(Perform_Result)
        df_1 = pd.DataFrame(Perform_Result)
        df_1.to_csv(pre_recall_f1_path, index=False, header=False)

        # confusion matrix 저장
        Confusion_Result = np.array(Confusion_Result)
        Confusion_Result = Confusion_Result.reshape((-1, 7))
        df_2 = pd.DataFrame(Confusion_Result)
        df_2.to_csv(confusion_path, index=False, header=False)

        total_end_time = time.time() - exper_start_time
        print('1회 실험 소요된 시간 ... : {:.2f}'.format(total_end_time))

#cov 0 layer freeze
class MoCo_AE_oversamp_2:
    def __init__(self, exper_num_, mj_num, s_mi_num, w_mi_num,K,
                 moco_batch_size, moco_epochs, moco_lr,
                 ae_batch_size, ae_epochs, ae_lr,
                 cnn_epochs, csv_name):

        self.exper_num_ = exper_num_                                                # 전체 실험 횟수
        self.mj_num = mj_num
        self.s_mi_num = s_mi_num
        self.w_mi_num = w_mi_num
        self.K = K                                                                  # K = queue(dictionary) size
        self.ae_batch_size = ae_batch_size
        self.ae_epochs = ae_epochs
        self.ae_lr = ae_lr
        self.moco_batch_size = moco_batch_size
        self.moco_epochs = moco_epochs
        self.moco_lr = moco_lr
        self.model_dir = '/model/save/moco'  # model 상위 경로 / model은 한 폴더 전부 저장
        self.plt_dir = '/plot/moco'  # plot 상위 경로
        self.cnn_epochs = cnn_epochs
        self.csv_name = csv_name

    def Run(self,model_name,fig_name):

        Perform_Result = []
        Confusion_Result = []

        Enc = model.Encoder().to(device)
        Dec = model.Decoder().to(device)

        for exper_num in range(self.exper_num_):

            self.moco = f'{model_name}_{exper_num+1}.pth'                     # model name
            self.fig = f'{fig_name}_{exper_num+1}.png'                        # figure name

            exper_start_time = time.time()

            print(f'{exper_num+1}번째 MoCo_AE 실험 진행중입니다 ===========================================================')

            '#1 Sampling'
            Tr_x, Tr_y, Te_x, Te_y = moco.Data_load(self.mj_num, self.s_mi_num, self.w_mi_num)
            query, key = moco.Augmentation(Tr_x[0], Tr_x[1], Tr_x[2], std_ratio=0.2)

            print('Sampling done')

            '#2 MoCo pre-train'
            model_q = model.Encoder().to(device)
            model_k = copy.deepcopy(model_q)

            moco.MoCo_train(query,key,model_q,model_k,device,self.K,
                              self.moco_batch_size,self.moco_lr,self.moco_epochs,self.model_dir,self.moco,temp=0.07)    #self.model = model_name


            '#3 AE(encoder부분만) fine -tuning'
            trained_MoCo_path = os.path.join(self.model_dir,self.moco)
            Enc.load_state_dict(torch.load(trained_MoCo_path))

            for name, param in Enc.named_parameters():
                if name in ['features.0.weight']:
                    param.requires_grad = False

            moco.AE_train(Enc,Dec,device,Tr_x,self.ae_lr,self.ae_batch_size,self.ae_epochs)

            '#4 latent plot 저장'
            moco.latent(exper_num, Te_x, Te_y, self.model_dir, f'enc_{self.ae_epochs}.pth', self.plt_dir, self.fig)

            '#5 Oversampling - MJ_train 갯수만큼'
            G_x1, G_y1 = moco.Oversamp(Enc, Dec, Tr_x, Tr_y, f'enc_{self.ae_epochs}.pth', f'dec_{self.ae_epochs}.pth', 900, 5)
            G_x2, G_y2 = moco.Oversamp(Enc, Dec, Tr_x, Tr_y, f'enc_{self.ae_epochs}.pth', f'dec_{self.ae_epochs}.pth', 800, 5)
            G_x3, G_y3 = moco.Oversamp(Enc, Dec, Tr_x, Tr_y, f'enc_{self.ae_epochs}.pth', f'dec_{self.ae_epochs}.pth', 800, 5)
            G_x4, G_y4 = moco.Oversamp(Enc, Dec, Tr_x, Tr_y, f'enc_{self.ae_epochs}.pth', f'dec_{self.ae_epochs}.pth', 800, 5)

            G_x = np.concatenate((G_x1, G_x2, G_x3, G_x4))
            G_y = np.concatenate((G_y1, G_y2, G_y3, G_y4))

            # augmentation
            Sum_Train_x = np.concatenate((Tr_x[0], Tr_x[1], Tr_x[2], G_x))
            Sum_Train_y = np.concatenate((Tr_y[0], Tr_y[1], Tr_y[2], G_y))

            '#6 Classification perform check'
            # Classification용 Data loader
            train_loader, test_loader = Cnn.OneD_Data_loader(Sum_Train_x, Sum_Train_y, Te_x, Te_y, 64, 32, 1)

            # CNN 구조 불러오기
            cnn = Cnn.OneD_CNN_first().to(device)

            # CNN Train ~ eval 까지 한번에
            confusion, precision, recall, f1 = Cnn.train_eval(train_loader, test_loader, cnn, 1e-4, self.cnn_epochs)

            perform = [precision, recall, f1]

            Perform_Result.append(perform)
            Confusion_Result.append(confusion)

            # presicison, recall, f1 저장
        pre_recall_f1_path = os.path.join('C:\\Users\\com\\Desktop\\pytorch\\save_performance\\MoCo_AE\\pre_recall_f1',self.csv_name)
        confusion_path = os.path.join('C:\\Users\\com\\Desktop\\pytorch\\save_performance\\MoCo_AE\\confusion',self.csv_name)

        Perform_Result = np.array(Perform_Result)
        df_1 = pd.DataFrame(Perform_Result)
        df_1.to_csv(pre_recall_f1_path, index=False, header=False)

        # confusion matrix 저장
        Confusion_Result = np.array(Confusion_Result)
        Confusion_Result = Confusion_Result.reshape((-1, 7))
        df_2 = pd.DataFrame(Confusion_Result)
        df_2.to_csv(confusion_path, index=False, header=False)

        total_end_time = time.time() - exper_start_time
        print('1회 실험 소요된 시간 ... : {:.2f}'.format(total_end_time))

class AE_MoCo_oversamp_1:
    def __init__(self, exper_num_,mj_num, s_mi_num, w_mi_num,K,
                 ae_batch_size,ae_epochs,ae_lr,
                 moco_batch_size,moco_epochs,moco_lr,
                 cnn_epochs,csv_name):

        self.exper_num_ = exper_num_                                                # 전체 실험 횟수
        self.mj_num = mj_num
        self.s_mi_num = s_mi_num
        self.w_mi_num = w_mi_num
        self.K = K                                                                  # K = queue(dictionary) size
        self.ae_batch_size = ae_batch_size
        self.ae_epochs = ae_epochs
        self.ae_lr = ae_lr
        self.moco_batch_size = moco_batch_size
        self.moco_epochs = moco_epochs
        self.moco_lr = moco_lr
        self.model_dir = '/model/save/moco'  # model 상위 경로 / model은 한 폴더 전부 저장
        self.plt_dir = '/plot/moco'  # plot 상위 경로
        self.cnn_epochs = cnn_epochs
        self.csv_name = csv_name                                                    # perform을 저장할 csv name

    def Run(self,model_name,fig_name):

        Perform_Result = []
        Confusion_Result = []

        Enc = model.Encoder().to(device)
        Dec = model.Decoder().to(device)

        for exper_num in range(self.exper_num_):

            self.moco = f'{model_name}_{exper_num+1}.pth'                            # model name
            self.fig = f'{fig_name}_{exper_num+1}.png'                               # figure name

            exper_start_time = time.time()

            print(f'{exper_num+1}번째 AE_MoCo 실험 진행중입니다 ===========================================================')

            '#1 Sampling'
            Tr_x, Tr_y, Te_x, Te_y = moco.Data_load(self.mj_num, self.s_mi_num, self.w_mi_num)
            query, key = moco.Augmentation(Tr_x[0], Tr_x[1], Tr_x[2], std_ratio=0.2)

            print('Sampling done')

            '#2 AE pre-train -> enc, dec 학습 후 저장'
            moco.AE_train(Enc,Dec,device,Tr_x,self.ae_lr,self.ae_batch_size,self.ae_epochs)

            '#3 MoCo fine-tuning'
            #pre-trained model(enc) load
            model_q = model.Encoder().to(device)
            trained_enc_path = os.path.join(self.model_dir, f'enc_{self.ae_epochs}.pth')
            model_q.load_state_dict(torch.load(trained_enc_path))

            model_k = copy.deepcopy(model_q)

            #model(enc) fine-tuning
            moco.MoCo_train_2(query,key,model_q,model_k,device,self.K,
                              self.moco_batch_size,self.moco_lr,self.moco_epochs,self.model_dir,self.moco,temp=0.07)    #self.model = model_name

            '#4 latent plot 저장'
            moco.latent(exper_num, Te_x, Te_y, self.model_dir, self.moco, self.plt_dir, self.fig)

            '#5 Oversampling - MJ_train 갯수만큼'
            G_x1, G_y1 = moco.Oversamp(Enc,Dec,Tr_x,Tr_y,self.moco,f'dec_{self.ae_epochs}.pth',900,5)
            G_x2, G_y2 = moco.Oversamp(Enc,Dec,Tr_x,Tr_y,self.moco,f'dec_{self.ae_epochs}.pth',800,5)
            G_x3, G_y3 = moco.Oversamp(Enc,Dec,Tr_x,Tr_y,self.moco,f'dec_{self.ae_epochs}.pth',800,5)
            G_x4, G_y4 = moco.Oversamp(Enc,Dec,Tr_x,Tr_y,self.moco,f'dec_{self.ae_epochs}.pth',800,5)

            G_x = np.concatenate((G_x1, G_x2, G_x3, G_x4))
            G_y = np.concatenate((G_y1, G_y2, G_y3, G_y4))

            # augmentation
            Sum_Train_x = np.concatenate((Tr_x[0],Tr_x[1],Tr_x[2], G_x))
            Sum_Train_y = np.concatenate((Tr_y[0],Tr_y[1],Tr_y[2], G_y))

            '#6 Classification perform check'
            # Classification용 Data loader
            train_loader, test_loader = Cnn.OneD_Data_loader(Sum_Train_x, Sum_Train_y, Te_x, Te_y, 64, 32, 1)

            # CNN 구조 불러오기
            cnn = Cnn.OneD_CNN_first().to(device)

            # CNN Train ~ eval 까지 한번에
            confusion, precision, recall, f1 = Cnn.train_eval(train_loader, test_loader, cnn, 1e-4, self.cnn_epochs)

            perform = [precision, recall, f1]

            Perform_Result.append(perform)
            Confusion_Result.append(confusion)

        # presicison, recall, f1 저장
        pre_recall_f1_path = os.path.join('C:\\Users\\com\\Desktop\\pytorch\\save_performance\\AE_MoCo\\pre_recall_f1',self.csv_name)
        confusion_path = os.path.join('C:\\Users\\com\\Desktop\\pytorch\\save_performance\\AE_MoCo\\confusion',self.csv_name)

        Perform_Result = np.array(Perform_Result)
        df_1 = pd.DataFrame(Perform_Result)
        df_1.to_csv(pre_recall_f1_path,index=False, header=False)

        # confusion matrix 저장
        Confusion_Result = np.array(Confusion_Result)
        Confusion_Result = Confusion_Result.reshape((-1, 7))
        df_2 = pd.DataFrame(Confusion_Result)
        df_2.to_csv(confusion_path,index=False, header=False)


        total_end_time = time.time() - exper_start_time
        print('1회 실험 소요된 시간 ... : {:.2f}'.format(total_end_time))

#cov 0 layer freeze
class AE_MoCo_oversamp_2:
    def __init__(self, exper_num_,mj_num, s_mi_num, w_mi_num,K,
                 ae_batch_size,ae_epochs,ae_lr,
                 moco_batch_size,moco_epochs,moco_lr,
                 cnn_epochs,csv_name):

        self.exper_num_ = exper_num_                                                # 전체 실험 횟수
        self.mj_num = mj_num
        self.s_mi_num = s_mi_num
        self.w_mi_num = w_mi_num
        self.K = K                                                                  # K = queue(dictionary) size
        self.ae_batch_size = ae_batch_size
        self.ae_epochs = ae_epochs
        self.ae_lr = ae_lr
        self.moco_batch_size = moco_batch_size
        self.moco_epochs = moco_epochs
        self.moco_lr = moco_lr
        self.model_dir = '/model/save/moco'  # model 상위 경로 / model은 한 폴더 전부 저장
        self.plt_dir = '/plot/moco'  # plot 상위 경로
        self.cnn_epochs = cnn_epochs
        self.csv_name = csv_name                                                    # perform을 저장할 csv name

    def Run(self,model_name,fig_name):

        Perform_Result = []
        Confusion_Result = []

        Enc = model.Encoder().to(device)
        Dec = model.Decoder().to(device)

        for exper_num in range(self.exper_num_):

            self.moco = f'{model_name}_{exper_num+1}.pth'                            # model name
            self.fig = f'{fig_name}_{exper_num+1}.png'                               # figure name

            exper_start_time = time.time()

            print(f'{exper_num+1}번째 AE_MoCo 실험 진행중입니다 ===========================================================')

            '#1 Sampling'
            Tr_x, Tr_y, Te_x, Te_y = moco.Data_load(self.mj_num, self.s_mi_num, self.w_mi_num)
            query, key = moco.Augmentation(Tr_x[0], Tr_x[1], Tr_x[2], std_ratio=0.2)

            print('Sampling done')

            '#2 AE pre-train -> enc, dec 학습 후 저장'
            moco.AE_train(Enc,Dec,device,Tr_x,self.ae_lr,self.ae_batch_size,self.ae_epochs)

            '#3 MoCo fine-tuning'
            #pre-trained model(enc) load
            model_q = model.Encoder().to(device)
            trained_enc_path = os.path.join(self.model_dir, f'enc_{self.ae_epochs}.pth')
            model_q.load_state_dict(torch.load(trained_enc_path))

            model_k = copy.deepcopy(model_q)

            #일부 layer parameter 고정
            for name, param in model_q.named_parameters():
                if name in ['features.0.weight']:
                    param.requires_grad = False


            #model(enc) fine-tuning
            moco.MoCo_train_2(query,key,model_q,model_k,device,self.K,
                              self.moco_batch_size,self.moco_lr,self.moco_epochs,self.model_dir,self.moco,temp=0.07)    #self.model = model_name

            '#4 latent plot 저장'
            moco.latent(exper_num, Te_x, Te_y, self.model_dir, self.moco, self.plt_dir, self.fig)

            '#5 Oversampling - MJ_train 갯수만큼'
            G_x1, G_y1 = moco.Oversamp(Enc,Dec,Tr_x,Tr_y,self.moco,f'dec_{self.ae_epochs}.pth',900,5)
            G_x2, G_y2 = moco.Oversamp(Enc,Dec,Tr_x,Tr_y,self.moco,f'dec_{self.ae_epochs}.pth',800,5)
            G_x3, G_y3 = moco.Oversamp(Enc,Dec,Tr_x,Tr_y,self.moco,f'dec_{self.ae_epochs}.pth',800,5)
            G_x4, G_y4 = moco.Oversamp(Enc,Dec,Tr_x,Tr_y,self.moco,f'dec_{self.ae_epochs}.pth',800,5)

            G_x = np.concatenate((G_x1, G_x2, G_x3, G_x4))
            G_y = np.concatenate((G_y1, G_y2, G_y3, G_y4))

            # augmentation
            Sum_Train_x = np.concatenate((Tr_x[0],Tr_x[1],Tr_x[2], G_x))
            Sum_Train_y = np.concatenate((Tr_y[0],Tr_y[1],Tr_y[2], G_y))

            '#6 Classification perform check'
            # Classification용 Data loader
            train_loader, test_loader = Cnn.OneD_Data_loader(Sum_Train_x, Sum_Train_y, Te_x, Te_y, 64, 32, 1)

            # CNN 구조 불러오기
            cnn = Cnn.OneD_CNN_first().to(device)

            # CNN Train ~ eval 까지 한번에
            confusion, precision, recall, f1 = Cnn.train_eval(train_loader, test_loader, cnn, 1e-4, self.cnn_epochs)

            perform = [precision, recall, f1]

            Perform_Result.append(perform)
            Confusion_Result.append(confusion)

            total_end_time = time.time() - exper_start_time
            print('1회 실험 소요된 시간 ... : {:.2f}'.format(total_end_time))

        # presicison, recall, f1 저장
        pre_recall_f1_path = os.path.join('C:\\Users\\com\\Desktop\\pytorch\\save_performance\\AE_MoCo\\pre_recall_f1',self.csv_name)
        confusion_path = os.path.join('C:\\Users\\com\\Desktop\\pytorch\\save_performance\\AE_MoCo\\confusion',self.csv_name)

        Perform_Result = np.array(Perform_Result)
        df_1 = pd.DataFrame(Perform_Result)
        df_1.to_csv(pre_recall_f1_path,index=False, header=False)

        # confusion matrix 저장
        Confusion_Result = np.array(Confusion_Result)
        Confusion_Result = Confusion_Result.reshape((-1, 7))
        df_2 = pd.DataFrame(Confusion_Result)
        df_2.to_csv(confusion_path,index=False, header=False)









