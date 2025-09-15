import torch
import warnings
import time
import os
import copy
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
import pytorch.Methodology.MoCo.Simulator.models as model
import pytorch.Methodology.MoCo.Simulator.train as tr
import pytorch.Methodology.MoCo.Simulator.oversampling as over
import pytorch.Methodology.MoCo.Simulator.utils as util
from torch.utils.data import Dataset,DataLoader
from sklearn import svm
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix,f1_score,roc_auc_score


class MoCo_MLP:
    def __init__(self, exper_num_, mj_num, s_mi_num, w_mi_num, K,
                 moco_batch_size, moco_epochs, moco_lr, M,
                 lincls_epochs, lincls_lr, csv_name):

        self.exper_num_ = exper_num_                                            # exper_num_ = 전체 실험 횟수
        self.Tr_Te_ratio = 7
        self.data_path = 'D:\\Data\\signal_data\\array\\normalization\\10240'
        self.mj_num = mj_num
        self.s_mi_num = s_mi_num
        self.w_mi_num = w_mi_num
        self.K = K                                                              # K = queue(dictionary) size
        self.moco_batch_size = moco_batch_size
        self.moco_epochs = moco_epochs
        self.moco_lr = moco_lr
        self.M = M                                                              # M = MoCo momentum value
        self.model_path = 'C:\\Users\\com\\Desktop\\pytorch\\model\\save\\moco'  # model 상위 경로 / model은 한 폴더 전부 저장
        self.plt_dir = 'C:\\Users\\com\\Desktop\\pytorch\\plot\\moco'           # plot 상위 경로
        self.lincls_lr = lincls_lr
        self.lincls_epochs = lincls_epochs
        self.pre_recall_f1_path = 'C:\\Users\\com\\Desktop\\pytorch\\save_performance\\MoCo\\Simulator\\pre_recall_f1'
        self.confusion_path = 'C:\\Users\\com\\Desktop\\pytorch\\save_performance\\MoCo\\Simulator\\confusion'
        self.AUROC_path = 'C:\\Users\\com\\Desktop\\pytorch\\save_performance\\MoCo\\Simulator\\AUROC'
        self.csv_name = csv_name


    def Run(self, model_name, fig_name):
        Perform_Result = []
        Confusion_Result = []
        AUROC_Result = []

        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        model_q = model.Encoder().to(device)
        model_k = copy.deepcopy(model_q)

        for exper_num in range(self.exper_num_):
            self.moco = f'{model_name}_{exper_num + 1}.pth'  # model name
            self.fig = f'{fig_name}_{exper_num + 1}.png'     # figure name

            exper_start_time = time.time()

            print(f'{exper_num + 1}번째 {model_name} 실험 진행 중입니다 ===========================================================')

            '#1 Sampling dataset'
            Tr_x, Tr_y, Te_x, Te_y = util.Data_sampling(self.Tr_Te_ratio, self.data_path, self.mj_num, self.s_mi_num, self.w_mi_num)
            query, key = util.Augmentation(Tr_x[0], Tr_x[1], Tr_x[2], std_ratio=0.3)

            print('Sampling done')

            '#2 MoCo train'
            model_q = model.Encoder().to(device)
            model_k = copy.deepcopy(model_q)

            tr.MoCo_train(query, key, model_q, model_k, device, self.K, self.moco_batch_size,
                            self.moco_lr, self.moco_epochs, self.model_path, self.moco, self.M)  # self.model = model_name

            '#3 Latent feature distribution plot save'
            util.latent(Te_x, Te_y, model_q, self.model_path, device, self.moco, self.plt_dir, self.fig)

            '#4 Oversampling - MJ_train 갯수만큼'
            G_z1, G_y1 = over.Oversamp_z(self.model_path, model_q, Tr_x, Tr_y, self.moco, device, 900, 5) # 900
            G_z2, G_y2 = over.Oversamp_z(self.model_path, model_q, Tr_x, Tr_y, self.moco, device, 800, 5) # 800
            G_z3, G_y3 = over.Oversamp_z(self.model_path, model_q, Tr_x, Tr_y, self.moco, device, 800, 5) # 800
            G_z4, G_y4 = over.Oversamp_z(self.model_path, model_q, Tr_x, Tr_y, self.moco, device, 800, 5) # 800

            G_z = np.concatenate((G_z1, G_z2, G_z3, G_z4))
            G_y = np.concatenate((G_y1, G_y2, G_y3, G_y4))

            # moco.latent(exper_num, Te_x, Te_y, model_q, self.model_path, self.moco, self.plt_dir, self.fig)

            '#5 Tr_x,Te_x의 latent z 구하기'
            Tr_z = over.Tr_z(Tr_x, self.model_path, model_q, self.moco, device)
            Te_z = over.Te_z(Te_x, self.model_path, model_q, self.moco, device)

            # augmentation
            Sum_Train_z = np.concatenate((Tr_z, G_z))
            Sum_Train_y = np.concatenate((Tr_y[0], Tr_y[1], Tr_y[2], G_y))

            '# 6-1 Classification perform check - MLP'
            # Classification용 Data loader
            trainset = tr.Cls_custom_data(Sum_Train_z, Sum_Train_y)
            Train_loader = DataLoader(trainset, batch_size=64, shuffle=True)  # 기존 batch 64

            testset = tr.Cls_custom_data(Te_z, Te_y)
            Test_loader = DataLoader(testset, batch_size=32, shuffle=True)    # 기존 batch 32

            # lincls(분류모델) 불러오기
            lincls = model.Latent_lincls().to(device)

            # Train ~ eval 까지 한번에
            confusion, precision, recall, f1 = tr.Pre_recall_f1(Train_loader, device, Test_loader, lincls,
                                                                self.lincls_lr, self.lincls_epochs)

            perform = [precision, recall, f1]

            Perform_Result.append(perform)
            Confusion_Result.append(confusion)

            '#6-2 AUROC'
            auroc = tr.AUROC(Sum_Train_z,Sum_Train_y,Te_z,Te_y)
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

class MoCo_SVM:
    def __init__(self, exper_num_, mj_num, s_mi_num, w_mi_num, K,
                 moco_batch_size, moco_epochs, moco_lr, M, csv_name):

        self.exper_num_ = exper_num_  # exper_num_ = 전체 실험 횟수
        self.Tr_Te_ratio = 7
        self.data_path = 'D:\\Data\\signal_data\\array\\normalization\\10240'
        self.mj_num = mj_num
        self.s_mi_num = s_mi_num
        self.w_mi_num = w_mi_num
        self.K = K  # K = queue(dictionary) size
        self.moco_batch_size = moco_batch_size
        self.moco_epochs = moco_epochs
        self.moco_lr = moco_lr
        self.M = M  # M = MoCo momentum value
        self.model_path = 'C:\\Users\\com\\Desktop\\pytorch\\model\\save\\moco'  # model 상위 경로 / model은 한 폴더 전부 저장
        self.plt_dir = 'C:\\Users\\com\\Desktop\\pytorch\\plot\\moco'  # plot 상위 경로
        self.pre_recall_f1_path = 'C:\\Users\\com\\Desktop\\pytorch\\save_performance\\MoCo\\Simulator\\pre_recall_f1'
        self.confusion_path = 'C:\\Users\\com\\Desktop\\pytorch\\save_performance\\MoCo\\Simulator\\confusion'
        self.AUROC_path = 'C:\\Users\\com\\Desktop\\pytorch\\save_performance\\MoCo\\Simulator\\AUROC'
        self.csv_name = csv_name

    def Run(self, model_name, fig_name):
        Perform_Result = []
        Confusion_Result = []
        AUROC_Result = []

        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        model_q = model.Encoder().to(device)
        model_k = copy.deepcopy(model_q)

        for exper_num in range(self.exper_num_):
            self.moco = f'{model_name}_{exper_num + 1}.pth'  # model name
            self.fig = f'{fig_name}_{exper_num + 1}.png'  # figure name

            exper_start_time = time.time()

            print( f'{exper_num + 1}번째 {model_name} 실험 진행 중입니다 ===========================================================')

            '#1 Sampling dataset'
            Tr_x, Tr_y, Te_x, Te_y = util.Data_sampling(self.Tr_Te_ratio, self.data_path, self.mj_num, self.s_mi_num,
                                                        self.w_mi_num)
            query, key = util.Augmentation(Tr_x[0], Tr_x[1], Tr_x[2], std_ratio=0.3)

            print('Sampling done')

            '#2 MoCo train'
            tr.MoCo_train(query, key, model_q, model_k, device, self.K, self.moco_batch_size,
                          self.moco_lr, self.moco_epochs, self.model_path, self.moco, self.M)  # self.model = model_name

            '#3 Latent feature distribution plot save'
            util.latent(exper_num, Te_x, Te_y, model_q, self.model_path, self.moco, device, self.plt_dir, self.fig)

            '#4 Oversampling - MJ_train 갯수만큼'
            G_z1, G_y1 = over.Oversamp_z(self.model_path, model_q, Tr_x, Tr_y, self.moco, device, 900, 5)
            G_z2, G_y2 = over.Oversamp_z(self.model_path, model_q, Tr_x, Tr_y, self.moco, device, 800, 5)
            G_z3, G_y3 = over.Oversamp_z(self.model_path, model_q, Tr_x, Tr_y, self.moco, device, 800, 5)
            G_z4, G_y4 = over.Oversamp_z(self.model_path, model_q, Tr_x, Tr_y, self.moco, device, 800, 5)

            G_z = np.concatenate((G_z1, G_z2, G_z3, G_z4))
            G_y = np.concatenate((G_y1, G_y2, G_y3, G_y4))

            # moco.latent(exper_num, Te_x, Te_y, model_q, self.model_path, self.moco, self.plt_dir, self.fig)

            '#5 Tr_x,Te_x의 latent z 구하기'
            Tr_z = over.Tr_z(Tr_x, self.model_path, model_q, self.moco, device)
            Te_z = over.Te_z(Te_x, self.model_path, model_q, self.moco, device)

            # augmentation
            Sum_Train_z = np.concatenate((Tr_z, G_z))
            Sum_Train_y = np.concatenate((Tr_y[0], Tr_y[1], Tr_y[2], G_y))

            '#6-1 Classification perform check - SVM'
            SVM = svm.SVC(kernel='rbf').fit(Sum_Train_z, Sum_Train_y)

            # prediction
            Pred_y = SVM.predict(Te_z)

            confusion = confusion_matrix(Te_y, Pred_y)
            accuracy = accuracy_score(Te_y, Pred_y)

            precision_ma = precision_score(Te_y, Pred_y, average='macro')
            recall_ma = recall_score(Te_y, Pred_y, average='macro')
            f1_ma = f1_score(Te_y, Pred_y, average='macro')

            precision_ma = round(precision_ma, 2)
            recall_ma = round(recall_ma, 2)
            f1_ma = round(f1_ma, 2)

            print('accuracy:%.2f, precision:%.2f, recall:%.2f, f1_score:%.2f' % (
            accuracy, precision_ma, recall_ma, f1_ma))

            perform = [precision_ma, recall_ma, f1_ma]

            Perform_Result.append(perform)
            Confusion_Result.append(confusion)

            '#6-2 AUROC'
            auroc = tr.AUROC(Sum_Train_z, Sum_Train_y, Te_z, Te_y)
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

class MoCo_KNN:
    def __init__(self, exper_num_, mj_num, s_mi_num, w_mi_num, K,
                 moco_batch_size, moco_epochs, moco_lr, M,
                 csv_name):

        self.exper_num_ = exper_num_  # exper_num_ = 전체 실험 횟수
        self.Tr_Te_ratio = 7
        self.data_path = 'D:\\Data\\signal_data\\array\\normalization\\10240'
        self.mj_num = mj_num
        self.s_mi_num = s_mi_num
        self.w_mi_num = w_mi_num
        self.K = K                                                              # K = queue(dictionary) size
        self.moco_batch_size = moco_batch_size
        self.moco_epochs = moco_epochs
        self.moco_lr = moco_lr
        self.M = M                                                              # M = MoCo momentum value
        self.model_path = 'C:\\Users\\com\\Desktop\\pytorch\\model\\save\\moco'  # model 상위 경로 / model은 한 폴더 전부 저장
        self.plt_dir = 'C:\\Users\\com\\Desktop\\pytorch\\plot\\moco'           # plot 상위 경로
        self.pre_recall_f1_path = 'C:\\Users\\com\\Desktop\\pytorch\\save_performance\\MoCo\\Simulator\\pre_recall_f1'
        self.confusion_path = 'C:\\Users\\com\\Desktop\\pytorch\\save_performance\\MoCo\\Simulator\\confusion'
        self.AUROC_path = 'C:\\Users\\com\\Desktop\\pytorch\\save_performance\\MoCo\\Simulator\\AUROC'
        self.csv_name = csv_name

    def Run(self, model_name, fig_name):
        Perform_Result = []
        Confusion_Result = []
        AUROC_Result = []

        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        model_q = model.Encoder().to(device)
        model_k = copy.deepcopy(model_q)

        for exper_num in range(self.exper_num_):
            self.moco = f'{model_name}_{exper_num + 1}.pth'  # model name
            self.fig = f'{fig_name}_{exper_num + 1}.png'  # figure name

            exper_start_time = time.time()

            print(f'{exper_num + 1}번째 {model_name} 실험 진행 중입니다 ===========================================================')

            '#1 Sampling dataset'
            Tr_x, Tr_y, Te_x, Te_y = util.Data_sampling(self.Tr_Te_ratio, self.data_path, self.mj_num, self.s_mi_num,
                                                        self.w_mi_num)
            query, key = util.Augmentation(Tr_x[0], Tr_x[1], Tr_x[2], std_ratio=0.3)

            print('Sampling done')

            '#2 MoCo train'
            tr.MoCo_train(query, key, model_q, model_k, device, self.K, self.moco_batch_size,
                          self.moco_lr, self.moco_epochs, self.model_path, self.moco, self.M)  # self.model = model_name

            '#3 Latent feature distribution plot save'
            # util.latent(exper_num, Te_x, Te_y, model_q, self.model_path, self.moco, device, self.plt_dir, self.fig)

            '#4 Oversampling - MJ_train 갯수만큼'
            G_z1, G_y1 = over.Oversamp_z(self.model_path, model_q, Tr_x, Tr_y, self.moco, device, 900, 5)
            G_z2, G_y2 = over.Oversamp_z(self.model_path, model_q, Tr_x, Tr_y, self.moco, device, 800, 5)
            G_z3, G_y3 = over.Oversamp_z(self.model_path, model_q, Tr_x, Tr_y, self.moco, device, 800, 5)
            G_z4, G_y4 = over.Oversamp_z(self.model_path, model_q, Tr_x, Tr_y, self.moco, device, 800, 5)

            G_z = np.concatenate((G_z1, G_z2, G_z3, G_z4))
            G_y = np.concatenate((G_y1, G_y2, G_y3, G_y4))

            # moco.latent(exper_num, Te_x, Te_y, model_q, self.model_path, self.moco, self.plt_dir, self.fig)

            '#5 Tr_x,Te_x의 latent z 구하기'
            Tr_z = over.Tr_z(Tr_x, self.model_path, model_q, self.moco, device)
            Te_z = over.Te_z(Te_x, self.model_path, model_q, self.moco, device)

            # augmentation
            Sum_Train_z = np.concatenate((Tr_z, G_z))
            Sum_Train_y = np.concatenate((Tr_y[0], Tr_y[1], Tr_y[2], G_y))

            '#6-1 Classification perform check - KNN'
            knn = KNeighborsClassifier(n_neighbors=5)
            knn.fit(Sum_Train_z, Sum_Train_y)

            # prediction
            Pred_y = knn.predict(Te_z)

            confusion = confusion_matrix(Te_y, Pred_y)
            accuracy = accuracy_score(Te_y, Pred_y)

            precision_ma = precision_score(Te_y, Pred_y, average='macro')
            recall_ma = recall_score(Te_y, Pred_y, average='macro')
            f1_ma = f1_score(Te_y, Pred_y, average='macro')

            precision_ma = round(precision_ma, 2)
            recall_ma = round(recall_ma, 2)
            f1_ma = round(f1_ma, 2)

            print('accuracy:%.2f, precision:%.2f, recall:%.2f, f1_score:%.2f' % (
            accuracy, precision_ma, recall_ma, f1_ma))

            perform = [precision_ma, recall_ma, f1_ma]

            Perform_Result.append(perform)
            Confusion_Result.append(confusion)

            '#6-2 AUROC'
            auroc = tr.AUROC(Sum_Train_z, Sum_Train_y, Te_z, Te_y)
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

class MoCo_Decision_tree:
    def __init__(self, exper_num_, mj_num, s_mi_num, w_mi_num, K,
                 moco_batch_size, moco_epochs, moco_lr, M,
                 csv_name):

        self.exper_num_ = exper_num_  # exper_num_ = 전체 실험 횟수
        self.Tr_Te_ratio = 7
        self.data_path = 'D:\\Data\\signal_data\\array\\normalization\\10240'
        self.mj_num = mj_num
        self.s_mi_num = s_mi_num
        self.w_mi_num = w_mi_num
        self.K = K  # K = queue(dictionary) size
        self.moco_batch_size = moco_batch_size
        self.moco_epochs = moco_epochs
        self.moco_lr = moco_lr
        self.M = M  # M = MoCo momentum value
        self.model_path = 'C:\\Users\\com\\Desktop\\pytorch\\model\\save\\moco'  # model 상위 경로 / model은 한 폴더 전부 저장
        self.plt_dir = 'C:\\Users\\com\\Desktop\\pytorch\\plot\\moco'  # plot 상위 경로
        self.pre_recall_f1_path = 'C:\\Users\\com\\Desktop\\pytorch\\save_performance\\MoCo\\Simulator\\pre_recall_f1'
        self.confusion_path = 'C:\\Users\\com\\Desktop\\pytorch\\save_performance\\MoCo\\Simulator\\confusion'
        self.AUROC_path = 'C:\\Users\\com\\Desktop\\pytorch\\save_performance\\MoCo\\Simulator\\AUROC'
        self.csv_name = csv_name

    def Run(self, model_name, fig_name):
        Perform_Result = []
        Confusion_Result = []
        AUROC_Result = []

        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        model_q = model.Encoder().to(device)
        model_k = copy.deepcopy(model_q)

        for exper_num in range(self.exper_num_):
            self.moco = f'{model_name}_{exper_num + 1}.pth'  # model name
            self.fig = f'{fig_name}_{exper_num + 1}.png'  # figure name

            exper_start_time = time.time()

            print(f'{exper_num + 1}번째 {model_name} 실험 진행 중입니다 ===========================================================')

            '#1 Sampling dataset'
            Tr_x, Tr_y, Te_x, Te_y = util.Data_sampling(self.Tr_Te_ratio, self.data_path, self.mj_num, self.s_mi_num,
                                                        self.w_mi_num)
            query, key = util.Augmentation(Tr_x[0], Tr_x[1], Tr_x[2], std_ratio=0.3)

            print('Sampling done')

            '#2 MoCo train'
            tr.MoCo_train(query, key, model_q, model_k, device, self.K, self.moco_batch_size,
                          self.moco_lr, self.moco_epochs, self.model_path, self.moco, self.M)  # self.model = model_name

            '#3 Latent feature distribution plot save'
            # util.latent(exper_num, Te_x, Te_y, model_q, self.model_path, self.moco, device, self.plt_dir, self.fig)

            '#4 Oversampling - MJ_train 갯수만큼'
            G_z1, G_y1 = over.Oversamp_z(self.model_path, model_q, Tr_x, Tr_y, self.moco, device, 1, 5) # 900
            G_z2, G_y2 = over.Oversamp_z(self.model_path, model_q, Tr_x, Tr_y, self.moco, device, 1, 5) # 800
            G_z3, G_y3 = over.Oversamp_z(self.model_path, model_q, Tr_x, Tr_y, self.moco, device, 1, 5) # 800
            G_z4, G_y4 = over.Oversamp_z(self.model_path, model_q, Tr_x, Tr_y, self.moco, device, 1, 5) # 800

            G_z = np.concatenate((G_z1, G_z2, G_z3, G_z4))
            G_y = np.concatenate((G_y1, G_y2, G_y3, G_y4))

            # moco.latent(exper_num, Te_x, Te_y, model_q, self.model_path, self.moco, self.plt_dir, self.fig)

            '#5 Tr_x,Te_x의 latent z 구하기'
            Tr_z = over.Tr_z(Tr_x, self.model_path, model_q, self.moco, device)
            Te_z = over.Te_z(Te_x, self.model_path, model_q, self.moco, device)

            # augmentation
            Sum_Train_z = np.concatenate((Tr_z, G_z))
            Sum_Train_y = np.concatenate((Tr_y[0], Tr_y[1], Tr_y[2], G_y))

            '#6-1 Classification perform check - Decision tree'
            Decision_tree = DecisionTreeClassifier(max_depth = 3)
            Decision_tree.fit(Sum_Train_z, Sum_Train_y)

            # prediction
            Pred_y = Decision_tree.predict(Te_z)

            confusion = confusion_matrix(Te_y, Pred_y)
            accuracy = accuracy_score(Te_y, Pred_y)

            precision_ma = precision_score(Te_y, Pred_y, average='macro')
            recall_ma = recall_score(Te_y, Pred_y, average='macro')
            f1_ma = f1_score(Te_y, Pred_y, average='macro')

            precision_ma = round(precision_ma, 2)
            recall_ma = round(recall_ma, 2)
            f1_ma = round(f1_ma, 2)

            print('accuracy:%.2f, precision:%.2f, recall:%.2f, f1_score:%.2f' % (
            accuracy, precision_ma, recall_ma, f1_ma))

            perform = [precision_ma, recall_ma, f1_ma]

            Perform_Result.append(perform)
            Confusion_Result.append(confusion)

            '#6-2 AUROC'
            auroc = tr.AUROC(Sum_Train_z, Sum_Train_y, Te_z, Te_y)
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

class MoCo_Random_forest:
    def __init__(self, exper_num_, mj_num, s_mi_num, w_mi_num, K,
                 moco_batch_size, moco_epochs, moco_lr, M,
                 csv_name):

        self.exper_num_ = exper_num_  # exper_num_ = 전체 실험 횟수
        self.Tr_Te_ratio = 7
        self.data_path = 'D:\\Data\\signal_data\\array\\normalization\\10240'
        self.mj_num = mj_num
        self.s_mi_num = s_mi_num
        self.w_mi_num = w_mi_num
        self.K = K  # K = queue(dictionary) size
        self.moco_batch_size = moco_batch_size
        self.moco_epochs = moco_epochs
        self.moco_lr = moco_lr
        self.M = M  # M = MoCo momentum value
        self.model_path = 'C:\\Users\\com\\Desktop\\pytorch\\model\\save\\moco'  # model 상위 경로 / model은 한 폴더 전부 저장
        self.plt_dir = 'C:\\Users\\com\\Desktop\\pytorch\\plot\\moco'  # plot 상위 경로
        self.pre_recall_f1_path = 'C:\\Users\\com\\Desktop\\pytorch\\save_performance\\MoCo\\Simulator\\pre_recall_f1'
        self.confusion_path = 'C:\\Users\\com\\Desktop\\pytorch\\save_performance\\MoCo\\Simulator\\confusion'
        self.AUROC_path = 'C:\\Users\\com\\Desktop\\pytorch\\save_performance\\MoCo\\Simulator\\AUROC'
        self.csv_name = csv_name

    def Run(self, model_name, fig_name):
        Perform_Result = []
        Confusion_Result = []
        AUROC_Result = []

        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        model_q = model.Encoder().to(device)
        model_k = copy.deepcopy(model_q)

        for exper_num in range(self.exper_num_):
            self.moco = f'{model_name}_{exper_num + 1}.pth'  # model name
            self.fig = f'{fig_name}_{exper_num + 1}.png'  # figure name

            exper_start_time = time.time()

            print(f'{exper_num + 1}번째 {model_name} 실험 진행 중입니다 ===========================================================')

            '#1 Sampling dataset'
            Tr_x, Tr_y, Te_x, Te_y = util.Data_sampling(self.Tr_Te_ratio, self.data_path, self.mj_num, self.s_mi_num,
                                                        self.w_mi_num)
            query, key = util.Augmentation(Tr_x[0], Tr_x[1], Tr_x[2], std_ratio=0.3)

            print('Sampling done')

            '#2 MoCo train'
            tr.MoCo_train(query, key, model_q, model_k, device, self.K, self.moco_batch_size,
                          self.moco_lr, self.moco_epochs, self.model_path, self.moco, self.M)  # self.model = model_name

            '#3 Latent feature distribution plot save'
            # util.latent(exper_num, Te_x, Te_y, model_q, self.model_path, self.moco, device, self.plt_dir, self.fig)

            '#4 Oversampling - MJ_train 갯수만큼'
            G_z1, G_y1 = over.Oversamp_z(self.model_path, model_q, Tr_x, Tr_y, self.moco, device, 900, 5)
            G_z2, G_y2 = over.Oversamp_z(self.model_path, model_q, Tr_x, Tr_y, self.moco, device, 800, 5)
            G_z3, G_y3 = over.Oversamp_z(self.model_path, model_q, Tr_x, Tr_y, self.moco, device, 800, 5)
            G_z4, G_y4 = over.Oversamp_z(self.model_path, model_q, Tr_x, Tr_y, self.moco, device, 800, 5)

            G_z = np.concatenate((G_z1, G_z2, G_z3, G_z4))
            G_y = np.concatenate((G_y1, G_y2, G_y3, G_y4))

            # moco.latent(exper_num, Te_x, Te_y, model_q, self.model_path, self.moco, self.plt_dir, self.fig)

            '#5 Tr_x,Te_x의 latent z 구하기'
            Tr_z = over.Tr_z(Tr_x, self.model_path, model_q, self.moco, device)
            Te_z = over.Te_z(Te_x, self.model_path, model_q, self.moco, device)

            # augmentation
            Sum_Train_z = np.concatenate((Tr_z, G_z))
            Sum_Train_y = np.concatenate((Tr_y[0], Tr_y[1], Tr_y[2], G_y))

            '#6-1 Classification perform check - Random forest'
            Random_forest = RandomForestClassifier()
            Random_forest.fit(Sum_Train_z, Sum_Train_y)

            # prediction
            Pred_y = Random_forest.predict(Te_z)

            confusion = confusion_matrix(Te_y, Pred_y)
            accuracy = accuracy_score(Te_y, Pred_y)

            precision_ma = precision_score(Te_y, Pred_y, average='macro')
            recall_ma = recall_score(Te_y, Pred_y, average='macro')
            f1_ma = f1_score(Te_y, Pred_y, average='macro')

            precision_ma = round(precision_ma, 2)
            recall_ma = round(recall_ma, 2)
            f1_ma = round(f1_ma, 2)

            print('accuracy:%.2f, precision:%.2f, recall:%.2f, f1_score:%.2f' % (
            accuracy, precision_ma, recall_ma, f1_ma))

            perform = [precision_ma, recall_ma, f1_ma]

            Perform_Result.append(perform)
            Confusion_Result.append(confusion)

            '#6-2 AUROC'
            auroc = tr.AUROC(Sum_Train_z, Sum_Train_y, Te_z, Te_y)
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


'# plot 전용'
'# 시각화 종류' \
'1: 원본 공간에서 train 데이터의 불균형 분포' \
'2: latent space에서 train 데이터의 불균형 분포' \
'3: 원본 공간에서 train+생성된 데이터의 분포' \
'4: latent space에서 train+생성된 데이터의 분포' \
'5: 원본공간에서 test 데이터의 분포' \
'6: latent space에서 test 데이터의 분포'

'시각화에서 각 데이터의 역할' \
'1: train 데이터: 원본 train 데이터으 불균형 정도를 강조' \
'2: train+생성된 데이터: 생성된 후 클래스 균형 개선 정도를 시각적으로 도출' \
'3: test 데이터: 모델의 일반화 성능을 test 데이터로 평가' \
'' \
''
class MoCo_MLP_plt:
    def __init__(self, exper_num_, mj_num, s_mi_num, w_mi_num, K,
                 moco_batch_size, moco_epochs, moco_lr, M,
                 plt_sub_dir):

        self.exper_num_ = exper_num_                                            # exper_num_ = 전체 실험 횟수
        self.Tr_Te_ratio = 7
        self.data_path = 'D:\\Data\\signal_data\\array\\normalization\\10240'
        self.mj_num = mj_num
        self.s_mi_num = s_mi_num
        self.w_mi_num = w_mi_num
        self.K = K                                                              # K = queue(dictionary) size
        self.moco_batch_size = moco_batch_size
        self.moco_epochs = moco_epochs
        self.moco_lr = moco_lr
        self.M = M                                                              # M = MoCo momentum value
        self.model_path = 'C:\\Users\\com\\Desktop\\pytorch\\model\\save\\moco'  # model 상위 경로 / model은 한 폴더 전부 저장
        self.plt_dir = 'C:\\Users\\com\\Desktop\\pytorch\\plot\\moco'           # plot 상위 경로
        self.plt_sub_dir = plt_sub_dir

    def Run(self, model_name, fig_name):

        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        model_q = model.Encoder().to(device)
        model_k = copy.deepcopy(model_q)

        for exper_num in range(self.exper_num_):
            self.moco = f'{model_name}_{exper_num + 1}.pth'  # model name
            self.fig = f'{fig_name}_{exper_num + 1}.png'     # figure name

            exper_start_time = time.time()

            print(f'{exper_num + 1}번째 {model_name} 실험 진행 중입니다 ===========================================================')

            '#1 Sampling dataset'
            Tr_x, Tr_y, Te_x, Te_y = util.Data_sampling(self.Tr_Te_ratio, self.data_path, self.mj_num, self.s_mi_num, self.w_mi_num)
            query, key = util.Augmentation(Tr_x[0], Tr_x[1], Tr_x[2], std_ratio=0.3)

            print('Sampling done')

            '#2 MoCo train'
            # model_q = model.Encoder().to(device)
            # model_k = copy.deepcopy(model_q)

            tr.MoCo_train(query, key, model_q, model_k, device, self.K, self.moco_batch_size,
                            self.moco_lr, self.moco_epochs, self.model_path, self.moco, self.M)  # self.model = model_name

            '#3 Latent feature distribution plot save'

            '#3-1 latent space에서 train 데이터의 분포'
            # util.latent(Te_x, Te_y, model_q, self.model_path, device, self.moco, self.plt_dir, self.fig)

            '#4 Oversampling - MJ_train 갯수만큼'
            G_z1, G_y1 = over.Oversamp_z(model_q, Tr_x, Tr_y, self.moco, device, 900, 5) # 900
            G_z2, G_y2 = over.Oversamp_z(model_q, Tr_x, Tr_y, self.moco, device, 800, 5) # 800
            G_z3, G_y3 = over.Oversamp_z(model_q, Tr_x, Tr_y, self.moco, device, 800, 5) # 800
            G_z4, G_y4 = over.Oversamp_z(model_q, Tr_x, Tr_y, self.moco, device, 800, 5) # 800

            G_z = np.concatenate((G_z1, G_z2, G_z3, G_z4))
            G_y = np.concatenate((G_y1, G_y2, G_y3, G_y4))

            # moco.latent(exper_num, Te_x, Te_y, model_q, self.model_path, self.moco, self.plt_dir, self.fig)

            '#5 Tr_x,Te_x의 latent z 구하기'
            Tr_z = over.Tr_z(Tr_x, model_q, self.moco, device)
            Te_z = over.Te_z(Te_x, model_q, self.moco, device)

            # augmentation
            Sum_Train_z = np.concatenate((Tr_z, G_z))
            Sum_Train_y = np.concatenate((Tr_y[0], Tr_y[1], Tr_y[2], G_y))

            '#5-1 latent space에서 (train+생성된 데이터)의 분포'
            colors = ['r', 'g', 'b', 'c', 'm', 'y', 'k']

            tsne = TSNE(n_components=2, random_state=42, perplexity=30, n_iter=1000)
            Sum_Train_z_reduced = tsne.fit_transform(Sum_Train_z)

            plt.ioff()

            plt.figure(figsize=(12, 10), dpi=200)
            for class_id in np.unique(Sum_Train_y):
                class_points = Sum_Train_z_reduced[Sum_Train_y == class_id]  # 해당 클래스 데이터
                plt.scatter(
                    class_points[:, 0],  # t-SNE 1축
                    class_points[:, 1],  # t-SNE 2축
                    # label=class_names[class_id],  # 범례로 표시할 클래스 이름
                    alpha=0.7,  # 투명도
                    c=colors[class_id],
                    s=5)  # 포인트 크기

            plt_path = os.path.join(self.plt_dir, self.plt_sub_dir , self.fig)

            plt.savefig(plt_path)
            plt.close()

            total_end_time = time.time() - exper_start_time
            print('1회 실험 소요된 시간 ... : {:.2f}'.format(total_end_time))


class MoCo_MLP_plt_2:
    def __init__(self, exper_num_, mj_num, s_mi_num, w_mi_num, K,
                 moco_batch_size, moco_epochs, moco_lr, M):

        self.exper_num_ = exper_num_                                            # exper_num_ = 전체 실험 횟수
        self.Tr_Te_ratio = 7
        self.data_path = 'D:\\Data\\signal_data\\array\\normalization\\10240'
        self.mj_num = mj_num
        self.s_mi_num = s_mi_num
        self.w_mi_num = w_mi_num
        self.K = K                                                              # K = queue(dictionary) size
        self.moco_batch_size = moco_batch_size
        self.moco_epochs = moco_epochs
        self.moco_lr = moco_lr
        self.M = M                                                              # M = MoCo momentum value
        self.model_path = 'C:\\Users\\com\\Desktop\\pytorch\\model\\save\\moco'  # model 상위 경로 / model은 한 폴더 전부 저장
        self.plt_dir = 'C:\\Users\\com\\Desktop\\pytorch\\plot\\moco'           # plot 상위 경로


    def Run(self, model_name, fig_name):

        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        model_q = model.Encoder().to(device)
        model_k = copy.deepcopy(model_q)

        for exper_num in range(self.exper_num_):
            self.moco = f'{model_name}_{exper_num + 1}.pth'  # model name
            self.fig = f'{fig_name}_{exper_num + 1}.png'     # figure name

            exper_start_time = time.time()

            print(f'{exper_num + 1}번째 {model_name} 실험 진행 중입니다 ===========================================================')

            '#1 Sampling dataset'
            Tr_x, Tr_y, Te_x, Te_y = util.Data_sampling(self.Tr_Te_ratio, self.data_path, self.mj_num, self.s_mi_num, self.w_mi_num)
            query, key = util.Augmentation(Tr_x[0], Tr_x[1], Tr_x[2], std_ratio=0.3)

            print('Sampling done')

            '#2 MoCo train'
            # model_q = model.Encoder().to(device)
            # model_k = copy.deepcopy(model_q)

            tr.MoCo_train(query, key, model_q, model_k, device, self.K, self.moco_batch_size,
                            self.moco_lr, self.moco_epochs, self.model_path, self.moco, self.M)  # self.model = model_name

            '#3 Latent feature distribution plot save'

            '#3-1 latent space에서 train 데이터의 분포'
            util.latent(Tr_x, Tr_y, model_q, self.model_path, device, self.moco, self.plt_dir, self.fig)
            # util.latent(exper_num, Te_x, Te_y, model_q, self.model_path, device, self.moco, self.plt_dir, self.fig)

            '#4 Oversampling - MJ_train 갯수만큼'
            G_z1, G_y1 = over.Oversamp_z(model_q, Tr_x, Tr_y, self.moco, device, 900, 5) # 900
            G_z2, G_y2 = over.Oversamp_z(model_q, Tr_x, Tr_y, self.moco, device, 800, 5) # 800
            G_z3, G_y3 = over.Oversamp_z(model_q, Tr_x, Tr_y, self.moco, device, 800, 5) # 800
            G_z4, G_y4 = over.Oversamp_z(model_q, Tr_x, Tr_y, self.moco, device, 800, 5) # 800

            G_z = np.concatenate((G_z1, G_z2, G_z3, G_z4))
            G_y = np.concatenate((G_y1, G_y2, G_y3, G_y4))

            # moco.latent(exper_num, Te_x, Te_y, model_q, self.model_path, self.moco, self.plt_dir, self.fig)

            '#5 Tr_x,Te_x의 latent z 구하기'
            Tr_z = over.Tr_z(Tr_x, model_q, self.moco, device)
            Te_z = over.Te_z(Te_x, model_q, self.moco, device)

            # augmentation
            Sum_Train_z = np.concatenate((Tr_z, G_z))
            Sum_Train_y = np.concatenate((Tr_y[0], Tr_y[1], Tr_y[2], G_y))

            '#5-1 latent space에서 (train+생성된 데이터)의 분포'
            colors = ['r', 'g', 'b', 'c', 'm', 'y', 'k']

            tsne = TSNE(n_components=2, random_state=42, perplexity=30, n_iter=1000)
            Sum_Train_z_reduced = tsne.fit_transform(Sum_Train_z)

            plt.ioff()

            plt.figure(figsize=(12, 10), dpi=200)
            for class_id in np.unique(Sum_Train_y):
                class_points = Sum_Train_z_reduced[Sum_Train_y == class_id]  # 해당 클래스 데이터
                plt.scatter(
                    class_points[:, 0],  # t-SNE 1축
                    class_points[:, 1],  # t-SNE 2축
                    # label=class_names[class_id],  # 범례로 표시할 클래스 이름
                    alpha=0.7,  # 투명도
                    c=colors[class_id],
                    s=5)  # 포인트 크기

            plt_path = os.path.join(self.plt_dir, self.plt_sub_dir, self.fig)

            plt.savefig(plt_path)
            plt.close()

            total_end_time = time.time() - exper_start_time
            print('1회 실험 소요된 시간 ... : {:.2f}'.format(total_end_time))

































