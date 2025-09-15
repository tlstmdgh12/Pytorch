import os
import torch
import warnings
import time
import numpy as np
import pandas as pd
import pytorch.Methodology.SimCLR.CWRU.models as model
import pytorch.Methodology.SimCLR.CWRU.utils as util
import pytorch.Methodology.SimCLR.CWRU.train as tr
import pytorch.Methodology.SimCLR.CWRU.oversampling as over
from torch.utils.data import Dataset, DataLoader
from sklearn import svm
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix,f1_score,roc_auc_score


class SimCLR_MLP:
    def __init__(self, exper_num_, imbal_ratio,
                 simclr_batch_size, simclr_lr, simclr_epochs, temperature,
                 lincls_lr, lincls_epochs, csv_name):

        self.exper_num_ = exper_num_
        self.normal_path = 'D:\\Data\\CWRU\\not_normalize\\1024\\Overlap_N'
        self.fault_path = 'D:\\Data\\CWRU\\not_normalize\\1024\\12k_FE_6'
        self.x = ['B7_x', 'I7_x', 'O7_x', 'B21_x', 'I21_x', 'O21_x']
        self.y = ['B7_y', 'I7_y', 'O7_y', 'B21_y', 'I21_y', 'O21_y']
        self.imbal_ratio = imbal_ratio
        self.Tr_Te_ratio = 8
        self.simclr_batch_size = simclr_batch_size
        self.simclr_lr = simclr_lr
        self.simclr_epochs = simclr_epochs
        self.temperature = temperature
        self.model_path = 'C:\\Users\\com\\Desktop\\pytorch\\model\\save\\simclr'    # model 상위 경로 / model은 한 폴더 전부 저장
        self.plt_dir = 'C:\\Users\\com\\Desktop\\pytorch\\plot\\simclr'             # model 상위 경로 / model은 한 폴더 전부 저장
        self.pre_recall_f1_path = 'C:\\Users\\com\\Desktop\\pytorch\\save_performance\\MoCo\\CWRU\\pre_recall_f1'
        self.confusion_path = 'C:\\Users\\com\\Desktop\\pytorch\\save_performance\\MoCo\\CWRU\\confusion'
        self.AUROC_path = 'C:\\Users\\com\\Desktop\\pytorch\\save_performance\\MoCo\\CWRU\\AUROC'
        self.lincls_lr = lincls_lr
        self.lincls_epochs = lincls_epochs
        self.csv_name = csv_name


    def Run(self, model_name, fig_name):
        Perform_Result = []
        Confusion_Result = []
        AUROC_Result = []

        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        Enc = model.Encoder().to(device)

        for exper_num in range(self.exper_num_):
            self.simclr = f'{model_name}_{exper_num + 1}.pth'   # model name
            self.fig = f'{fig_name}_{exper_num + 1}.png'        # figure name

            exper_start_time = time.time()

            print(f'{exper_num + 1}번째 {model_name} 실험 진행 중입니다 ===========================================================')

            '#1 Sampling dataset'
            Tr_x, Tr_y, Te_x, Te_y = util.Data_sampling(self.normal_path, self.fault_path, self.x, self.y, self.imbal_ratio, self.Tr_Te_ratio)
            query, key = util.Augmentation(Tr_x,std_ratio=0.3)


            '#2 SimCLR train'
            tr.SimCLR_train(query, key, Enc, device, self.simclr_batch_size, self.simclr_lr, self.simclr_epochs,
                            self.temperature,self.model_path, self.simclr)

            '#3 Oversampling - Mj_train 개수만큼'
            G_z, G_y = over.Oversamp_z(Enc, Tr_x, Tr_y, self.model_path, self.simclr, device, 2500, 5)

            '#4 Trained model(SimCLR)을 활용하여 Tr_x,Te_x의 latent z 구하기'
            Tr_z = over.Tr_z(Tr_x, self.model_path, Enc, self.simclr, device)
            Te_z = over.Te_z(Te_x, self.model_path, Enc, self.simclr, device)

            # augmentation
            Sum_Train_z = np.concatenate((Tr_z, G_z))
            Sum_Train_y = np.concatenate((Tr_y, G_y))

            '#5-1 Classification perform check - MLP'
            cls_trainset = tr.Cls_custom_data(Sum_Train_z, Sum_Train_y)
            cls_trainloader = DataLoader(cls_trainset, batch_size=64, shuffle=True)  # 기존 batch 64

            cls_testset = tr.Cls_custom_data(Te_z, Te_y)
            cls_testloader = DataLoader(cls_testset, batch_size=32, shuffle=True)  # 기존 batch 64

            # lincls(분류모델) 불러오기
            lincls = model.Latent_lincls().to(device)

            # train ~ eval까지 한번에
            confusion, precision, recall, f1 = tr.Pre_recall_f1(cls_trainloader, cls_testloader,
                                                                 lincls, device, self.lincls_lr, self.lincls_epochs)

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

class SimCLR_SVM:
    def __init__(self, exper_num_, imbal_ratio,
                 simclr_batch_size, simclr_lr, simclr_epochs, temperature,
                 csv_name):

        self.exper_num_ = exper_num_
        self.normal_path = 'D:\\Data\\CWRU\\not_normalize\\1024\\Overlap_N'
        self.fault_path = 'D:\\Data\\CWRU\\not_normalize\\1024\\12k_FE_6'
        self.x = ['B7_x', 'I7_x', 'O7_x', 'B21_x', 'I21_x', 'O21_x']
        self.y = ['B7_y', 'I7_y', 'O7_y', 'B21_y', 'I21_y', 'O21_y']
        self.imbal_ratio = imbal_ratio
        self.Tr_Te_ratio = 8
        self.simclr_batch_size = simclr_batch_size
        self.simclr_lr = simclr_lr
        self.simclr_epochs = simclr_epochs
        self.temperature = temperature
        self.model_path = 'C:\\Users\\com\\Desktop\\pytorch\\model\\save\\simclr'    # model 상위 경로 / model은 한 폴더 전부 저장
        self.plt_dir = 'C:\\Users\\com\\Desktop\\pytorch\\plot\\simclr'             # model 상위 경로 / model은 한 폴더 전부 저장
        self.pre_recall_f1_path = 'C:\\Users\\com\\Desktop\\pytorch\\save_performance\\MoCo\\CWRU\\pre_recall_f1'
        self.confusion_path = 'C:\\Users\\com\\Desktop\\pytorch\\save_performance\\MoCo\\CWRU\\confusion'
        self.AUROC_path = 'C:\\Users\\com\\Desktop\\pytorch\\save_performance\\MoCo\\CWRU\\AUROC'
        self.csv_name = csv_name


    def Run(self, model_name, fig_name):
        Perform_Result = []
        Confusion_Result = []
        AUROC_Result = []

        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        Enc = model.Encoder().to(device)

        for exper_num in range(self.exper_num_):
            self.simclr = f'{model_name}_{exper_num + 1}.pth'   # model name
            self.fig = f'{fig_name}_{exper_num + 1}.png'        # figure name

            exper_start_time = time.time()

            print(f'{exper_num + 1}번째 {model_name} 실험 진행 중입니다 ===========================================================')

            '#1 Sampling dataset'
            Tr_x, Tr_y, Te_x, Te_y = util.Data_sampling(self.normal_path, self.fault_path, self.x, self.y, self.imbal_ratio, self.Tr_Te_ratio)
            query, key = util.Augmentation(Tr_x,std_ratio=0.3)


            '#2 SimCLR train'
            tr.SimCLR_train(query, key, Enc, device, self.simclr_batch_size, self.simclr_lr, self.simclr_epochs,
                            self.temperature,self.model_path, self.simclr)

            '#3 Oversampling - Mj_train 개수만큼'
            G_z, G_y = over.Oversamp_z(Enc, Tr_x, Tr_y, self.model_path, self.simclr, device, 2500, 5)

            '#4 Trained model(SimCLR)을 활용하여 Tr_x,Te_x의 latent z 구하기'
            Tr_z = over.Tr_z(Tr_x, self.model_path, Enc, self.simclr, device)
            Te_z = over.Te_z(Te_x, self.model_path, Enc, self.simclr, device)

            # augmentation
            Sum_Train_z = np.concatenate((Tr_z, G_z))
            Sum_Train_y = np.concatenate((Tr_y, G_y))

            '#5-1 Classification perform check - SVM'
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

            '#5-2 AUROC'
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

class SimCLR_KNN:
    def __init__(self, exper_num_, imbal_ratio,
                 simclr_batch_size, simclr_lr, simclr_epochs, temperature,
                 csv_name):

        self.exper_num_ = exper_num_
        self.normal_path = 'D:\\Data\\CWRU\\not_normalize\\1024\\Overlap_N'
        self.fault_path = 'D:\\Data\\CWRU\\not_normalize\\1024\\12k_FE_6'
        self.x = ['B7_x', 'I7_x', 'O7_x', 'B21_x', 'I21_x', 'O21_x']
        self.y = ['B7_y', 'I7_y', 'O7_y', 'B21_y', 'I21_y', 'O21_y']
        self.imbal_ratio = imbal_ratio
        self.Tr_Te_ratio = 8
        self.simclr_batch_size = simclr_batch_size
        self.simclr_lr = simclr_lr
        self.simclr_epochs = simclr_epochs
        self.temperature = temperature
        self.model_path = 'C:\\Users\\com\\Desktop\\pytorch\\model\\save\\simclr'    # model 상위 경로 / model은 한 폴더 전부 저장
        self.plt_dir = 'C:\\Users\\com\\Desktop\\pytorch\\plot\\simclr'             # model 상위 경로 / model은 한 폴더 전부 저장
        self.pre_recall_f1_path = 'C:\\Users\\com\\Desktop\\pytorch\\save_performance\\MoCo\\CWRU\\pre_recall_f1'
        self.confusion_path = 'C:\\Users\\com\\Desktop\\pytorch\\save_performance\\MoCo\\CWRU\\confusion'
        self.AUROC_path = 'C:\\Users\\com\\Desktop\\pytorch\\save_performance\\MoCo\\CWRU\\AUROC'
        self.csv_name = csv_name


    def Run(self, model_name, fig_name):
        Perform_Result = []
        Confusion_Result = []
        AUROC_Result = []

        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        Enc = model.Encoder().to(device)

        for exper_num in range(self.exper_num_):
            self.simclr = f'{model_name}_{exper_num + 1}.pth'   # model name
            self.fig = f'{fig_name}_{exper_num + 1}.png'        # figure name

            exper_start_time = time.time()

            print(f'{exper_num + 1}번째 {model_name} 실험 진행 중입니다 ===========================================================')

            '#1 Sampling dataset'
            Tr_x, Tr_y, Te_x, Te_y = util.Data_sampling(self.normal_path, self.fault_path, self.x, self.y, self.imbal_ratio, self.Tr_Te_ratio)
            query, key = util.Augmentation(Tr_x,std_ratio=0.3)


            '#2 SimCLR train'
            tr.SimCLR_train(query, key, Enc, device, self.simclr_batch_size, self.simclr_lr, self.simclr_epochs,
                            self.temperature,self.model_path, self.simclr)

            '#3 Oversampling - Mj_train 개수만큼'
            G_z, G_y = over.Oversamp_z(Enc, Tr_x, Tr_y, self.model_path, self.simclr, device, 2500, 5)

            '#4 Trained model(SimCLR)을 활용하여 Tr_x,Te_x의 latent z 구하기'
            Tr_z = over.Tr_z(Tr_x, self.model_path, Enc, self.simclr, device)
            Te_z = over.Te_z(Te_x, self.model_path, Enc, self.simclr, device)

            # augmentation
            Sum_Train_z = np.concatenate((Tr_z, G_z))
            Sum_Train_y = np.concatenate((Tr_y, G_y))

            '#5-1 Classification perform check - KNN'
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

            '#5-2 AUROC'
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

class SimCLR_Decision_tree:
    def __init__(self, exper_num_, imbal_ratio,
                 simclr_batch_size, simclr_lr, simclr_epochs, temperature,
                 csv_name):

        self.exper_num_ = exper_num_
        self.normal_path = 'D:\\Data\\CWRU\\not_normalize\\1024\\Overlap_N'
        self.fault_path = 'D:\\Data\\CWRU\\not_normalize\\1024\\12k_FE_6'
        self.x = ['B7_x', 'I7_x', 'O7_x', 'B21_x', 'I21_x', 'O21_x']
        self.y = ['B7_y', 'I7_y', 'O7_y', 'B21_y', 'I21_y', 'O21_y']
        self.imbal_ratio = imbal_ratio
        self.Tr_Te_ratio = 8
        self.simclr_batch_size = simclr_batch_size
        self.simclr_lr = simclr_lr
        self.simclr_epochs = simclr_epochs
        self.temperature = temperature
        self.model_path = 'C:\\Users\\com\\Desktop\\pytorch\\model\\save\\simclr'    # model 상위 경로 / model은 한 폴더 전부 저장
        self.plt_dir = 'C:\\Users\\com\\Desktop\\pytorch\\plot\\simclr'             # model 상위 경로 / model은 한 폴더 전부 저장
        self.pre_recall_f1_path = 'C:\\Users\\com\\Desktop\\pytorch\\save_performance\\MoCo\\CWRU\\pre_recall_f1'
        self.confusion_path = 'C:\\Users\\com\\Desktop\\pytorch\\save_performance\\MoCo\\CWRU\\confusion'
        self.AUROC_path = 'C:\\Users\\com\\Desktop\\pytorch\\save_performance\\MoCo\\CWRU\\AUROC'
        self.csv_name = csv_name


    def Run(self, model_name, fig_name):
        Perform_Result = []
        Confusion_Result = []
        AUROC_Result = []

        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        Enc = model.Encoder().to(device)

        for exper_num in range(self.exper_num_):
            self.simclr = f'{model_name}_{exper_num + 1}.pth'   # model name
            self.fig = f'{fig_name}_{exper_num + 1}.png'        # figure name

            exper_start_time = time.time()

            print(f'{exper_num + 1}번째 {model_name} 실험 진행 중입니다 ===========================================================')

            '#1 Sampling dataset'
            Tr_x, Tr_y, Te_x, Te_y = util.Data_sampling(self.normal_path, self.fault_path, self.x, self.y, self.imbal_ratio, self.Tr_Te_ratio)
            query, key = util.Augmentation(Tr_x,std_ratio=0.3)


            '#2 SimCLR train'
            tr.SimCLR_train(query, key, Enc, device, self.simclr_batch_size, self.simclr_lr, self.simclr_epochs,
                            self.temperature,self.model_path, self.simclr)

            '#3 Oversampling - Mj_train 개수만큼'
            G_z, G_y = over.Oversamp_z(Enc, Tr_x, Tr_y, self.model_path, self.simclr, device, 2500, 5)

            '#4 Trained model(SimCLR)을 활용하여 Tr_x,Te_x의 latent z 구하기'
            Tr_z = over.Tr_z(Tr_x, self.model_path, Enc, self.simclr, device)
            Te_z = over.Te_z(Te_x, self.model_path, Enc, self.simclr, device)

            # augmentation
            Sum_Train_z = np.concatenate((Tr_z, G_z))
            Sum_Train_y = np.concatenate((Tr_y, G_y))

            '#5-1 Classification perform check - Decision tree'
            Decision_tree = DecisionTreeClassifier(max_depth=3)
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

            print('accuracy:%.2f, precision:%.2f, recall:%.2f, f1_score:%.2f' % (accuracy, precision_ma, recall_ma, f1_ma))

            perform = [precision_ma, recall_ma, f1_ma]

            Perform_Result.append(perform)
            Confusion_Result.append(confusion)

            '#5-2 AUROC'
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

class SimCLR_Random_forest:
    def __init__(self, exper_num_, imbal_ratio,
                 simclr_batch_size, simclr_lr, simclr_epochs, temperature,
                 csv_name):

        self.exper_num_ = exper_num_
        self.normal_path = 'D:\\Data\\CWRU\\not_normalize\\1024\\Overlap_N'
        self.fault_path = 'D:\\Data\\CWRU\\not_normalize\\1024\\12k_FE_6'
        self.x = ['B7_x', 'I7_x', 'O7_x', 'B21_x', 'I21_x', 'O21_x']
        self.y = ['B7_y', 'I7_y', 'O7_y', 'B21_y', 'I21_y', 'O21_y']
        self.imbal_ratio = imbal_ratio
        self.Tr_Te_ratio = 8
        self.simclr_batch_size = simclr_batch_size
        self.simclr_lr = simclr_lr
        self.simclr_epochs = simclr_epochs
        self.temperature = temperature
        self.model_path = 'C:\\Users\\com\\Desktop\\pytorch\\model\\save\\simclr'    # model 상위 경로 / model은 한 폴더 전부 저장
        self.plt_dir = 'C:\\Users\\com\\Desktop\\pytorch\\plot\\simclr'             # model 상위 경로 / model은 한 폴더 전부 저장
        self.pre_recall_f1_path = 'C:\\Users\\com\\Desktop\\pytorch\\save_performance\\MoCo\\CWRU\\pre_recall_f1'
        self.confusion_path = 'C:\\Users\\com\\Desktop\\pytorch\\save_performance\\MoCo\\CWRU\\confusion'
        self.AUROC_path = 'C:\\Users\\com\\Desktop\\pytorch\\save_performance\\MoCo\\CWRU\\AUROC'
        self.csv_name = csv_name


    def Run(self, model_name, fig_name):
        Perform_Result = []
        Confusion_Result = []
        AUROC_Result = []

        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        Enc = model.Encoder().to(device)

        for exper_num in range(self.exper_num_):
            self.simclr = f'{model_name}_{exper_num + 1}.pth'   # model name
            self.fig = f'{fig_name}_{exper_num + 1}.png'        # figure name

            exper_start_time = time.time()

            print(f'{exper_num + 1}번째 {model_name} 실험 진행 중입니다 ===========================================================')

            '#1 Sampling dataset'
            Tr_x, Tr_y, Te_x, Te_y = util.Data_sampling(self.normal_path, self.fault_path, self.x, self.y, self.imbal_ratio, self.Tr_Te_ratio)
            query, key = util.Augmentation(Tr_x,std_ratio=0.3)


            '#2 SimCLR train'
            tr.SimCLR_train(query, key, Enc, device, self.simclr_batch_size, self.simclr_lr, self.simclr_epochs,
                            self.temperature,self.model_path, self.simclr)

            '#3 Oversampling - Mj_train 개수만큼'
            G_z, G_y = over.Oversamp_z(Enc, Tr_x, Tr_y, self.model_path, self.simclr, device, 2500, 5)

            '#4 Trained model(SimCLR)을 활용하여 Tr_x,Te_x의 latent z 구하기'
            Tr_z = over.Tr_z(Tr_x, self.model_path, Enc, self.simclr, device)
            Te_z = over.Te_z(Te_x, self.model_path, Enc, self.simclr, device)

            # augmentation
            Sum_Train_z = np.concatenate((Tr_z, G_z))
            Sum_Train_y = np.concatenate((Tr_y, G_y))

            '#5-1 Classification perform check - Random forest'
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

            print('accuracy:%.2f, precision:%.2f, recall:%.2f, f1_score:%.2f' % (accuracy, precision_ma, recall_ma, f1_ma))

            perform = [precision_ma, recall_ma, f1_ma]

            Perform_Result.append(perform)
            Confusion_Result.append(confusion)

            '#5-2 AUROC'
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
