import torch
import warnings
import time
import os
import copy
import warnings
import numpy as np
import pandas as pd
import MoCo.Simulator.models as model
import MoCo.Simulator.train as tr
import MoCo.Simulator.oversampling as over
import MoCo.Simulator.utils as util
from torch.utils.data import Dataset,DataLoader
from sklearn import svm
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix,f1_score,roc_auc_score
from sklearn.naive_bayes import GaussianNB
from sklearn.multiclass import OneVsRestClassifier

class MoCo_SVM:
    def __init__(self, exper_num_, mj_num, s_mi_num, w_mi_num, K,
                 moco_batch_size, moco_epochs, moco_lr, M,
                 lincls_epochs ,csv_name):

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
            tr.MoCo_train(query, key, model_q, model_k, device, self.K, self.moco_batch_size,
                            self.moco_lr, self.moco_epochs, self.model_path, self.moco, self.M)  # self.model = model_name

            '#3 Latent feature distribution plot save'
            util.latent(exper_num, Te_x, Te_y, model_q, self.model_path, device, self.moco, self.plt_dir, self.fig)

            '#4 Oversampling - MJ_train 갯수만큼'
            G_z1, G_y1 = over.Oversamp_z(model_q, Tr_x, Tr_y, self.moco, 900, 5)
            G_z2, G_y2 = over.Oversamp_z(model_q, Tr_x, Tr_y, self.moco, 800, 5)
            G_z3, G_y3 = over.Oversamp_z(model_q, Tr_x, Tr_y, self.moco, 800, 5)
            G_z4, G_y4 = over.Oversamp_z(model_q, Tr_x, Tr_y, self.moco, 800, 5)

            G_z = np.concatenate((G_z1, G_z2, G_z3, G_z4))
            G_y = np.concatenate((G_y1, G_y2, G_y3, G_y4))

            # moco.latent(exper_num, Te_x, Te_y, model_q, self.model_path, self.moco, self.plt_dir, self.fig)

            '#5 Tr_x,Te_x의 latent z 구하기'
            tr_z = over.Tr_z(Tr_x, model_q, self.moco, device)
            te_z = over.Te_z(Te_x, model_q, self.moco, device)

            # augmentation
            Sum_Train_z = np.concatenate((tr_z, G_z))
            Sum_Train_y = np.concatenate((Tr_y[0], Tr_y[1], Tr_y[2], G_y))

            '#6-1 Classification perform check - SVM'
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

            '#6-2 AUROC'
            auroc = tr.AUROC(Sum_Train_z,Sum_Train_y,te_z,Te_y)
            AUROC_Result.append(auroc)

            total_end_time = time.time() - exper_start_time
            print('1회 실험 소요된 시간 ... : {:.2f}'.format(total_end_time))

        pre_recall_f1_path = os.path.join(self.pre_recall_f1_path, self.csv_name)
        confusion_path = os.path.join(self.confusion_path, self.csv_name)
        AUROC_path = os.path.join(self.AUROC_path, self.csv_name)

        if not os.path.exists(pre_recall_f1_path):
            os.mkdir(pre_recall_f1_path)

        if not os.path.exists(confusion_path):
            os.mkdir(confusion_path)

        if not os.path.exists(AUROC_path):
            os.mkdir(AUROC_path)

        # presicison, recall, f1 저장
        Perform_Result = np.array(Perform_Result)
        df_1 = pd.DataFrame(Perform_Result)
        df_1.to_csv(pre_recall_f1_path, index=False, header=False)

        # confusion matrix 저장
        Confusion_Result = np.array(Confusion_Result)
        Confusion_Result = Confusion_Result.reshape((-1, 7))
        df_2 = pd.DataFrame(Confusion_Result)
        df_2.to_csv(confusion_path, index=False, header=False)

        # AUROC 저장
        AUROC_Result = np.array(AUROC_Result)
        df_3 = pd.DataFrame(AUROC_Result)
        df_3.to_csv(AUROC_path, index=False, header=False)

