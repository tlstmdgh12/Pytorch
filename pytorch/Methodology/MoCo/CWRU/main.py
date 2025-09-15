import torch
import warnings
import time
import os
import copy
import warnings
import numpy as np
import math
import pandas as pd
import pytorch.Methodology.MoCo.CWRU.models as model
import pytorch.Methodology.MoCo.CWRU.train as tr
import pytorch.Methodology.MoCo.CWRU.oversampling as over
import pytorch.Methodology.MoCo.CWRU.utils as util
from torch.utils.data import Dataset,DataLoader
from sklearn import svm
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix,f1_score,roc_auc_score


class MoCo_MLP:
    def __init__(self, exper_num_, imbal_ratio, K,
                 moco_batch_size, moco_epochs, moco_lr,
                 lincls_epochs, lincls_lr, csv_name):

        self.exper_num_ = exper_num_
        self.normal_path = 'E:\\Bearing\\Data\\CWRU\\not_normalize\\1024\\Overlap_N'
        self.faults_path = 'E:\\Bearing\\Data\\CWRU\\not_normalize\\1024\\12k_FE_6'
        self.x = ['B7_x', 'I7_x', 'O7_x', 'B21_x', 'I21_x', 'O21_x']    # B(볼), I(내경), O(외경) / 7 = 약한고장, 21 = 강한고장
        self.y = ['B7_y', 'I7_y', 'O7_y', 'B21_y', 'I21_y', 'O21_y']
        self.imbal_ratio = imbal_ratio
        self.split_ratio = 8
        self.K = K  # K = queue(dictionary) size
        self.moco_batch_size = moco_batch_size
        self.moco_epochs = moco_epochs
        self.moco_lr = moco_lr
        self.model_path = 'C:\\Users\\신승호\\Desktop\\pycharm\\tmdgh1\\pytorch\\model\\save\\moco'  # model 상위 경로 / model은 한 폴더 전부 저장
        self.plt_dir = 'C:\\Users\\신승호\\Desktop\\pycharm\\tmdgh1\\pytorch\\plot\\moco'           # plot 상위 경로
        self.pre_recall_f1_path = 'C:\\Users\\신승호\\Desktop\\pycharm\\tmdgh1\\pytorch\\save_performance\\MoCo\\CWRU\\pre_recall_f1'
        self.confusion_path = 'C:\\Users\\신승호\\Desktop\\pycharm\\tmdgh1\\pytorch\\save_performance\\MoCo\\CWRU\\confusion'
        self.AUROC_path = 'C:\\Users\\신승호\\Desktop\\pycharm\\tmdgh1\\pytorch\\save_performance\\MoCo\\CWRU\\AUROC'
        self.lincls_epochs = lincls_epochs
        self.lincls_lr = lincls_lr
        self.csv_name = csv_name


    def Run(self, model_name, fig_name):
        Perform_Result = []
        Confusion_Result = []
        AUROC_Result = []

        for exper_num in range(self.exper_num_):
            self.moco = f'{model_name}_{exper_num + 1}.pth'  # model name
            self.fig = f'{fig_name}_{exper_num + 1}.png'     # figure name

            exper_start_time = time.time()

            print(f'{exper_num + 1}번째 {model_name} 실험 진행 중입니다 ===========================================================')

            device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

            model_q = model.Encoder().to(device)
            model_k = copy.deepcopy(model_q)

            '#1 Sampling'
            Tr_x, Tr_y, Te_x, Te_y = util.Data_sampling(self.normal_path, self.faults_path, self.x, self.y, self.imbal_ratio, self.split_ratio)

            print('Sampling done')

            '#2 MoCo train'
            query, key = util.Augmentation(Tr_x,std_ratio=0.3)
            tr.MoCo_train(query, key, model_q, model_k, device, self.K,self.moco_batch_size,
                            self.moco_lr, self.moco_epochs, self.model_path, self.moco,
                            temp=0.07)  # self.model = model_name

            '#3 Latent plot save'
            # moco.latent(exper_num, Te_x, Te_y, model_q,self.model_path,  self.moco, self.plt_dir, self.fig)

            '#4 Oversampling - MJ_train 갯수만큼'
            G_z, G_y = over.Oversamp_z(self.model_path, model_q, Tr_x, Tr_y, self.moco, device, 2500, 5)  #원래 2500

            '#5 Tr_x,te_x의 latent z 구하기'
            Tr_z = over.Tr_z(self.model_path, Tr_x, model_q, self.moco, device)
            Te_z = over.Te_z(self.model_path, Te_x, model_q, self.moco, device)

            # augmentation
            Sum_Train_z = np.concatenate((Tr_z, G_z))
            Sum_Train_y = np.concatenate((Tr_y, G_y))

            '#6-1 Classification perform check - MLP'
            # Classification용 Data loader
            trainset = tr.Cls_custom_data(Sum_Train_z, Sum_Train_y)
            Train_loader = DataLoader(trainset, batch_size=64, shuffle=True)

            testset = tr.Cls_custom_data(Te_z, Te_y)
            Test_loader = DataLoader(testset, batch_size=32, shuffle=True)

            # lincls(분류모델) 불러오기
            lincls = model.Latent_lincls().to(device)

            # train ~ eval 까지 한번에
            confusion, precision, recall, f1 = tr.Pre_recall_f1(Train_loader, Test_loader, lincls, device, self.lincls_lr, self.lincls_epochs)

            perform = [precision, recall, f1]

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

class MoCo_SVM:
    def __init__(self, exper_num_, imbal_ratio, K,
                 moco_batch_size, moco_epochs, moco_lr,
                 csv_name):

        self.exper_num_ = exper_num_
        self.normal_path = 'E:\\Bearing\\Data\\CWRU\\not_normalize\\1024\\Overlap_N'
        self.faults_path = 'E:\\Bearing\\Data\\CWRU\\not_normalize\\1024\\12k_FE_6'
        self.x = ['B7_x', 'I7_x', 'O7_x', 'B21_x', 'I21_x', 'O21_x']
        self.y = ['B7_y', 'I7_y', 'O7_y', 'B21_y', 'I21_y', 'O21_y']
        self.imbal_ratio = imbal_ratio
        self.split_ratio = 8
        self.K = K  # K = queue(dictionary) size
        self.moco_batch_size = moco_batch_size
        self.moco_epochs = moco_epochs
        self.moco_lr = moco_lr
        self.model_path = 'C:\\Users\\신승호\\Desktop\\pycharm\\tmdgh1\\pytorch\\model\\save\\moco'  # model 상위 경로 / model은 한 폴더 전부 저장
        self.plt_dir = 'C:\\Users\\신승호\\Desktop\\pycharm\\tmdgh1\\pytorch\\plot\\moco'           # plot 상위 경로
        self.pre_recall_f1_path = 'C:\\Users\\신승호\\Desktop\\pycharm\\tmdgh1\\pytorch\\save_performance\\MoCo\\CWRU\\pre_recall_f1'
        self.confusion_path = 'C:\\Users\\신승호\\Desktop\\pycharm\\tmdgh1\\pytorch\\save_performance\\MoCo\\CWRU\\confusion'
        self.AUROC_path = 'C:\\Users\\신승호\\Desktop\\pycharm\\tmdgh1\\pytorch\\save_performance\\MoCo\\CWRU\\AUROC'
        self.csv_name = csv_name

    def Run(self, model_name, fig_name):
        Perform_Result = []
        Confusion_Result = []
        AUROC_Result = []

        for exper_num in range(self.exper_num_):
            self.moco = f'{model_name}_{exper_num + 1}.pth'  # model name
            self.fig = f'{fig_name}_{exper_num + 1}.png'     # figure name

            exper_start_time = time.time()

            print(f'{exper_num + 1}번째 {model_name} 실험 진행 중입니다 ===========================================================')

            device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

            model_q = model.Encoder().to(device)
            model_k = copy.deepcopy(model_q)

            '#1 Sampling'
            Tr_x, Tr_y, Te_x, Te_y = util.Data_sampling(self.normal_path, self.faults_path, self.x, self.y,self.imbal_ratio, self.split_ratio)
            query, key = util.Augmentation(Tr_x,std_ratio=0.3)

            print('Sampling done')

            '#2 MoCo train'
            tr.MoCo_train(query, key, model_q, model_k, device, self.K,self.moco_batch_size,
                            self.moco_lr, self.moco_epochs, self.model_path, self.moco,
                            temp=0.07)  # self.model = model_name

            '#3 latent plot 저장'
            # moco.latent(exper_num, Te_x, Te_y, model_q,self.model_path,  self.moco, self.plt_dir, self.fig)

            '#4 Oversampling - (major - minor) 갯수만큼'
            G_z, G_y = over.Oversamp_z(self.model_path, model_q, Tr_x, Tr_y, self.moco, device, 2500, 5)

            '#5 Tr_x,te_x의 latent z 구하기'
            Tr_z = over.Tr_z(self.model_path, Tr_x,model_q,self.moco,device)
            Te_z = over.Te_z(self.model_path, Te_x,model_q,self.moco,device)

            # augmentation
            Sum_Train_z = np.concatenate((Tr_z, G_z))
            Sum_Train_y = np.concatenate((Tr_y, G_y))

            '#6-1 F1-score'
            SVM = svm.SVC(kernel='rbf').fit(Sum_Train_z, Sum_Train_y)

            # prediction
            Pred_y = SVM.predict(Te_z)

            accuracy = accuracy_score(Te_y, Pred_y)
            precision_ma = round(precision_score(Te_y, Pred_y, average='macro'), 2)
            recall_ma = round(recall_score(Te_y, Pred_y, average='macro'), 2)
            f1_ma = round(f1_score(Te_y, Pred_y, average='macro'), 2)

            print('accuracy:%.2f, precision:%.2f, recall:%.2f, f1_score:%.2f' % (
                accuracy, precision_ma, recall_ma, f1_ma))

            Perform_Result.append([precision_ma, recall_ma, f1_ma])

            confusion = confusion_matrix(Te_y, Pred_y)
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
    def __init__(self, exper_num_, imbal_ratio, K,
                 moco_batch_size, moco_epochs, moco_lr,
                 csv_name):

        self.exper_num_ = exper_num_
        self.normal_path = 'E:\\Bearing\\Data\\CWRU\\not_normalize\\1024\\Overlap_N'
        self.faults_path = 'E:\\Bearing\\Data\\CWRU\\not_normalize\\1024\\12k_FE_6'
        self.x = ['B7_x', 'I7_x', 'O7_x', 'B21_x', 'I21_x', 'O21_x']
        self.y = ['B7_y', 'I7_y', 'O7_y', 'B21_y', 'I21_y', 'O21_y']
        self.imbal_ratio = imbal_ratio
        self.split_ratio = 8
        self.K = K  # K = queue(dictionary) size
        self.moco_batch_size = moco_batch_size
        self.moco_epochs = moco_epochs
        self.moco_lr = moco_lr
        self.model_path = 'C:\\Users\\신승호\\Desktop\\pycharm\\tmdgh1\\pytorch\\model\\save\\moco'  # model 상위 경로 / model은 한 폴더 전부 저장
        self.plt_dir = 'C:\\Users\\신승호\\Desktop\\pycharm\\tmdgh1\\pytorch\\plot\\moco'  # plot 상위 경로
        self.pre_recall_f1_path = 'C:\\Users\\신승호\\Desktop\\pycharm\\tmdgh1\\pytorch\\save_performance\\MoCo\\CWRU\\pre_recall_f1'
        self.confusion_path = 'C:\\Users\\신승호\\Desktop\\pycharm\\tmdgh1\\pytorch\\save_performance\\MoCo\\CWRU\\confusion'
        self.AUROC_path = 'C:\\Users\\신승호\\Desktop\\pycharm\\tmdgh1\\pytorch\\save_performance\\MoCo\\CWRU\\AUROC'
        self.csv_name = csv_name


    def Run(self, model_name, fig_name):
        Perform_Result = []
        Confusion_Result = []
        AUROC_Result = []

        for exper_num in range(self.exper_num_):
            self.moco = f'{model_name}_{exper_num + 1}.pth'  # model name
            self.fig = f'{fig_name}_{exper_num + 1}.png'     # figure name

            exper_start_time = time.time()

            print(f'{exper_num + 1}번째 {model_name} 실험 진행중입니다 ===========================================================')

            device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

            model_q = model.Encoder().to(device)
            model_k = copy.deepcopy(model_q)

            '#1 Sampling'
            Tr_x, Tr_y, Te_x, Te_y = util.Data_sampling(self.normal_path, self.faults_path, self.x, self.y,self.imbal_ratio, self.split_ratio)
            query, key = util.Augmentation(Tr_x,std_ratio=0.3)

            print('Sampling done')

            '#2 MoCo pre-train'
            tr.MoCo_train(query, key, model_q, model_k, device, self.K,self.moco_batch_size,
                            self.moco_lr, self.moco_epochs, self.model_path, self.moco,
                            temp=0.07)  # self.model = model_name

            '#3 latent plot 저장'
            # moco.latent(exper_num, Te_x, Te_y, model_q,self.model_path,  self.moco, self.plt_dir, self.fig)

            '#4 Oversampling - MJ_train 갯수만큼'
            G_z, G_y = over.Oversamp_z(self.model_path, model_q, Tr_x, Tr_y, self.moco, device, 2500, 5)

            '#5 Tr_x,te_x의 latent z 구하기'
            Tr_z = over.Tr_z(self.model_path, Tr_x, model_q, self.moco,device)
            Te_z = over.Te_z(self.model_path, Te_x, model_q, self.moco,device)

            # augmentation
            Sum_Train_z = np.concatenate((Tr_z, G_z))
            Sum_Train_y = np.concatenate((Tr_y, G_y))

            '#6-1 F1-score'
            KNN = KNeighborsClassifier()
            KNN.fit(Sum_Train_z, Sum_Train_y)
            Pred_y = KNN.predict(Te_z)

            accuracy = accuracy_score(Te_y, Pred_y)
            precision_ma = round(precision_score(Te_y, Pred_y, average='macro'), 2)
            recall_ma = round(recall_score(Te_y, Pred_y, average='macro'), 2)
            f1_ma = round(f1_score(Te_y, Pred_y, average='macro'), 2)

            print('accuracy:%.2f, precision:%.2f, recall:%.2f, f1_score:%.2f' % (
                accuracy, precision_ma, recall_ma, f1_ma))

            Perform_Result.append([precision_ma, recall_ma, f1_ma])

            confusion = confusion_matrix(Te_y, Pred_y)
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

class MoCo_Deicision_tree:
    def __init__(self, exper_num_, imbal_ratio, K,
                 moco_batch_size, moco_epochs, moco_lr,
                 csv_name):

        self.exper_num_ = exper_num_
        self.normal_path = 'E:\\Bearing\\Data\\CWRU\\not_normalize\\1024\\Overlap_N'
        self.faults_path = 'E:\\Bearing\\Data\\CWRU\\not_normalize\\1024\\12k_FE_6'
        self.x = ['B7_x', 'I7_x', 'O7_x', 'B21_x', 'I21_x', 'O21_x']
        self.y = ['B7_y', 'I7_y', 'O7_y', 'B21_y', 'I21_y', 'O21_y']
        self.imbal_ratio = imbal_ratio
        self.split_ratio = 8
        self.K = K  # K = queue(dictionary) size
        self.moco_batch_size = moco_batch_size
        self.moco_epochs = moco_epochs
        self.moco_lr = moco_lr
        self.model_path = 'C:\\Users\\신승호\\Desktop\\pycharm\\tmdgh1\\pytorch\\model\\save\\moco'  # model 상위 경로 / model은 한 폴더 전부 저장
        self.plt_dir = 'C:\\Users\\신승호\\Desktop\\pycharm\\tmdgh1\\pytorch\\plot\\moco'  # plot 상위 경로
        self.pre_recall_f1_path = 'C:\\Users\\신승호\\Desktop\\pycharm\\tmdgh1\\pytorch\\save_performance\\MoCo\\CWRU\\pre_recall_f1'
        self.confusion_path = 'C:\\Users\\신승호\\Desktop\\pycharm\\tmdgh1\\pytorch\\save_performance\\MoCo\\CWRU\\confusion'
        self.AUROC_path = 'C:\\Users\\신승호\\Desktop\\pycharm\\tmdgh1\\pytorch\\save_performance\\MoCo\\CWRU\\AUROC'
        self.csv_name = csv_name


    def Run(self, model_name, fig_name):
        Perform_Result = []
        Confusion_Result = []
        AUROC_Result = []

        for exper_num in range(self.exper_num_):
            self.moco = f'{model_name}_{exper_num + 1}.pth'  # model name
            self.fig = f'{fig_name}_{exper_num + 1}.png'     # figure name

            exper_start_time = time.time()

            print(f'{exper_num + 1}번째 {model_name} 실험 진행중입니다 ===========================================================')

            device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

            model_q = model.Encoder().to(device)
            model_k = copy.deepcopy(model_q)

            '#1 Sampling'
            Tr_x, Tr_y, Te_x, Te_y = util.Data_sampling(self.normal_path, self.faults_path, self.x, self.y,self.imbal_ratio, self.split_ratio)
            query, key = util.Augmentation(Tr_x,std_ratio=0.3)

            print('Sampling done')

            '#2 MoCo pre-train'
            tr.MoCo_train(query, key, model_q, model_k, device, self.K,self.moco_batch_size,
                            self.moco_lr, self.moco_epochs, self.model_path, self.moco,
                            temp=0.07)  # self.model = model_name

            '#3 latent plot 저장'
            # moco.latent(exper_num, Te_x, Te_y, model_q,self.model_path,  self.moco, self.plt_dir, self.fig)

            '#4 Oversampling - MJ_train 갯수만큼'
            G_z, G_y = over.Oversamp_z(self.model_path, model_q, Tr_x, Tr_y, self.moco, device, 2500, 5)

            '#5 Tr_x,te_x의 latent z 구하기'
            Tr_z = over.Tr_z(self.model_path, Tr_x, model_q, self.moco, device)
            Te_z = over.Te_z(self.model_path, Te_x, model_q, self.moco, device)

            # augmentation
            Sum_Train_z = np.concatenate((Tr_z, G_z))
            Sum_Train_y = np.concatenate((Tr_y, G_y))

            '#6-1 F1-score'
            DecisionTree = DecisionTreeClassifier()
            DecisionTree.fit(Sum_Train_z, Sum_Train_y)
            Pred_y = DecisionTree.predict(Te_z)

            accuracy = accuracy_score(Te_y, Pred_y)
            precision_ma = round(precision_score(Te_y, Pred_y, average='macro'), 2)
            recall_ma = round(recall_score(Te_y, Pred_y, average='macro'), 2)
            f1_ma = round(f1_score(Te_y, Pred_y, average='macro'), 2)

            print('accuracy:%.2f, precision:%.2f, recall:%.2f, f1_score:%.2f' % (
                accuracy, precision_ma, recall_ma, f1_ma))

            Perform_Result.append([precision_ma, recall_ma, f1_ma])

            confusion = confusion_matrix(Te_y, Pred_y)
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
    def __init__(self, exper_num_, imbal_ratio, K,
                 moco_batch_size, moco_epochs, moco_lr,
                 csv_name):

        self.exper_num_ = exper_num_
        self.normal_path = 'E:\\Bearing\\Data\\CWRU\\not_normalize\\1024\\Overlap_N'
        self.faults_path = 'E:\\Bearing\\Data\\CWRU\\not_normalize\\1024\\12k_FE_6'
        self.x = ['B7_x', 'I7_x', 'O7_x', 'B21_x', 'I21_x', 'O21_x']
        self.y = ['B7_y', 'I7_y', 'O7_y', 'B21_y', 'I21_y', 'O21_y']
        self.imbal_ratio = imbal_ratio
        self.split_ratio = 8
        self.K = K  # K = queue(dictionary) size
        self.moco_batch_size = moco_batch_size
        self.moco_epochs = moco_epochs
        self.moco_lr = moco_lr
        self.model_path = 'C:\\Users\\신승호\\Desktop\\pycharm\\tmdgh1\\pytorch\\model\\save\\moco'  # model 상위 경로 / model은 한 폴더 전부 저장
        self.plt_dir = 'C:\\Users\\신승호\\Desktop\\pycharm\\tmdgh1\\pytorch\\plot\\moco'  # plot 상위 경로
        self.pre_recall_f1_path = 'C:\\Users\\신승호\\Desktop\\pycharm\\tmdgh1\\pytorch\\save_performance\\MoCo\\CWRU\\pre_recall_f1'
        self.confusion_path = 'C:\\Users\\신승호\\Desktop\\pycharm\\tmdgh1\\pytorch\\save_performance\\MoCo\\CWRU\\confusion'
        self.AUROC_path = 'C:\\Users\\신승호\\Desktop\\pycharm\\tmdgh1\\pytorch\\save_performance\\MoCo\\CWRU\\AUROC'
        self.csv_name = csv_name


    def Run(self, model_name, fig_name):
        Perform_Result = []
        Confusion_Result = []
        AUROC_Result = []

        for exper_num in range(self.exper_num_):
            self.moco = f'{model_name}_{exper_num + 1}.pth'  # model name
            self.fig = f'{fig_name}_{exper_num + 1}.png'  # figure name

            exper_start_time = time.time()

            print(
                f'{exper_num + 1}번째 {model_name} 실험 진행중입니다 ===========================================================')

            device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

            model_q = model.Encoder().to(device)
            model_k = copy.deepcopy(model_q)

            '#1 Sampling'
            Tr_x, Tr_y, Te_x, Te_y = util.Data_sampling(self.normal_path, self.faults_path, self.x, self.y, self.imbal_ratio, self.split_ratio)
            query, key = util.Augmentation(Tr_x, std_ratio=0.3)

            print('Sampling done')

            '#2 MoCo pre-train'
            tr.MoCo_train(query, key, model_q, model_k, device, self.K, self.moco_batch_size,
                          self.moco_lr, self.moco_epochs, self.model_path, self.moco,
                          temp=0.07)  # self.model = model_name

            '#3 latent plot 저장'
            # moco.latent(exper_num, Te_x, Te_y, model_q,self.model_path,  self.moco, self.plt_dir, self.fig)

            '#4 Oversampling - MJ_train 갯수만큼'
            G_z, G_y = over.Oversamp_z(self.model_path, model_q, Tr_x, Tr_y, self.moco, device, 2500, 5)

            '#5 Tr_x,te_x의 latent z 구하기'
            Tr_z = over.Tr_z(self.model_path, Tr_x, model_q, self.moco, device)
            Te_z = over.Te_z(self.model_path, Te_x, model_q, self.moco, device)

            # augmentation
            Sum_Train_z = np.concatenate((Tr_z, G_z))
            Sum_Train_y = np.concatenate((Tr_y, G_y))

            '#6-1 F1-score'
            Random_forest = RandomForestClassifier()
            Random_forest.fit(Sum_Train_z, Sum_Train_y)
            Pred_y = Random_forest.predict(Te_z)

            accuracy = accuracy_score(Te_y, Pred_y)
            precision_ma = round(precision_score(Te_y, Pred_y, average='macro'), 2)
            recall_ma = round(recall_score(Te_y, Pred_y, average='macro'), 2)
            f1_ma = round(f1_score(Te_y, Pred_y, average='macro'), 2)

            print('accuracy:%.2f, precision:%.2f, recall:%.2f, f1_score:%.2f' % (
            accuracy, precision_ma, recall_ma, f1_ma))

            Perform_Result.append([precision_ma, recall_ma, f1_ma])

            confusion = confusion_matrix(Te_y, Pred_y)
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


