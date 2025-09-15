import torch
import torch.nn as nn
import warnings
import torch.optim as optim
import time
import os
import copy
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pytorch.Methodology.CGAN.CWRU.models as model
import pytorch.Methodology.CGAN.CWRU.train as tr
import pytorch.Methodology.CGAN.CWRU.utils as util
import pytorch.Methodology.CGAN.CWRU.oversampling as over
from sklearn.manifold import TSNE
from torch.utils.data import Dataset,DataLoader
from sklearn import svm
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix,f1_score,roc_auc_score

class CGAN_MLP:
    def __init__(self, exper_num_, imbal_ratio,
                 cgan_batch, cgan_lr, cgan_epochs, generated_num,
                 cls_lr, cls_epochs, csv_name):

        self.exper_num_ = exper_num_                                            # exper_num_ = 전체 실험 횟수
        self.Tr_Te_ratio = 7
        self.normal_path = 'E:\\Bearing\\Data\\CWRU\\not_normalize\\1024\\Overlap_N'
        self.faults_path = 'E:\\Bearing\\Data\\CWRU\\not_normalize\\1024\\12k_FE_6'
        self.x = ['B7_x', 'I7_x', 'O7_x', 'B21_x', 'I21_x', 'O21_x']
        self.y = ['B7_y', 'I7_y', 'O7_y', 'B21_y', 'I21_y', 'O21_y']
        self.imbal_ratio = imbal_ratio
        self.split_ratio = 8
        self.cgan_batch = cgan_batch
        self.cgan_lr = cgan_lr
        self.cgan_epochs = cgan_epochs
        self.g_dir = 'C:\\Users\\신승호\\Desktop\\save_path\\model\\save\\generator'
        self.generated_num = generated_num                                      # class 별 생성 개수
        self.plt_dir = 'C:\\Users\\com\\Desktop\\pytorch\\plot\\moco'           # plot 상위 경로
        self.cls_lr = cls_lr
        self.cls_epochs = cls_epochs
        self.pre_recall_f1_path = 'C:\\Users\\신승호\\Desktop\\save_path\\save_performance\\CGAN\\CWRU\\pre_recall_f1'
        self.confusion_path = 'C:\\Users\\신승호\\Desktop\\save_path\\save_performance\\CGAN\\CWRU\\confusion'
        self.AUROC_path = 'C:\\Users\\신승호\\Desktop\\save_path\\save_performance\\CGAN\\CWRU\\AUROC'
        self.csv_name = csv_name

    def Run(self, model_name, fig_name):
        Perform_Result = []
        Confusion_Result = []
        AUROC_Result = []

        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        G = model.Generator().to(device)
        D = model.Discriminator().to(device)

        for exper_num in range(self.exper_num_):
            self.generator = f'{model_name}_{exper_num +1}.pth'
            self.fig = f'{fig_name}_{exper_num + 1}.png'  # figure name

            exper_start_time = time.time()

            print(f'{exper_num + 1}번째 {model_name} 실험 진행 중입니다 ===========================================================')

            '#1 Sampling dataset'
            Tr_x, Tr_y, Te_x, Te_y = util.Data_sampling(self.normal_path, self.faults_path, self.x, self.y,
                                                        self.imbal_ratio, self.split_ratio)

            '#2 CGAN train'
            tr.CGAN_train(Tr_x, Tr_y, self.cgan_batch, G, D, self.cgan_epochs, device, self.g_dir, self.generator)

            '#3 Oversampling'
            g_x1, g_y1 = over.Oversamp_signal(G, device, self.g_dir, self.generator, self.generated_num, class_condition=1)
            g_x2, g_y2 = over.Oversamp_signal(G, device, self.g_dir, self.generator, self.generated_num, class_condition=2)
            g_x3, g_y3 = over.Oversamp_signal(G, device, self.g_dir, self.generator, self.generated_num, class_condition=3)
            g_x4, g_y4 = over.Oversamp_signal(G, device, self.g_dir, self.generator, self.generated_num, class_condition=4)
            g_x5, g_y5 = over.Oversamp_signal(G, device, self.g_dir, self.generator, self.generated_num, class_condition=5)
            g_x6, g_y6 = over.Oversamp_signal(G, device, self.g_dir, self.generator, self.generated_num, class_condition=6)

            Sum_Train_x = np.concatenate((Tr_x, g_x1, g_x2, g_x3, g_x4, g_x5, g_x6))
            Sum_Train_y = np.concatenate((Tr_y, g_y1, g_y2, g_y3, g_y4, g_y5, g_y6 ))

            '#4 Original space에서 (train+생성된 데이터)의 분포 plot'
            # colors = ['r', 'g', 'b', 'c', 'm', 'y', 'k']
            #
            # tsne = TSNE(n_components=2, random_state=42, perplexity=30, n_iter=1000)
            # Sum_Train_x_reduced = tsne.fit_transform(Sum_Train_x)
            #
            # plt.ioff()
            #
            # plt.figure(figsize=(12, 10), dpi=200)
            # for class_id in np.unique(Sum_Train_y):
            #     class_points = Sum_Train_x_reduced[Sum_Train_y == class_id]  # 해당 클래스 데이터
            #     plt.scatter(
            #         class_points[:, 0],  # t-SNE 1축
            #         class_points[:, 1],  # t-SNE 2축
            #         # label=class_names[class_id],  # 범례로 표시할 클래스 이름
            #         alpha=0.7,  # 투명도
            #         c=colors[class_id],
            #         s=5)  # 포인트 크기
            #
            # plt_path = os.path.join(self.plt_dir, self.plt_sub_dir, self.fig)
            #
            # plt.savefig(plt_path)
            # plt.close()
            #
            # total_end_time = time.time() - exper_start_time
            # print('1회 실험 소요된 시간 ... : {:.2f}'.format(total_end_time))
            '#5-1 classification perform check - MLP'
            cls_trainset = tr.Custom_data(Sum_Train_x, Sum_Train_y)
            cls_trainloader = DataLoader(cls_trainset, batch_size=64, shuffle=True)

            cls_testset = tr.Custom_data(Te_x, Te_y)
            cls_testloader = DataLoader(cls_testset, batch_size=32, shuffle=True)

            # 분류 모델 불러오기
            Classifier_ = model.Classifier().to(device)

            confusion, precision, recall, f1 = tr.Pre_recall_f1(cls_trainloader, cls_testloader,
                                                                Classifier_, device, self.cls_lr, self.cls_epochs)

            perform = [precision, recall, f1]

            Perform_Result.append(perform)
            Confusion_Result.append(confusion)

            '#5-2 AUROC'
            auroc = tr.AUROC(Sum_Train_x, Sum_Train_y, Te_x, Te_y)
            AUROC_Result.append(auroc)

            total_end_time = time.time() - exper_start_time
            print('1회 실험 소요된 시간 ... : {:.2f}'.format(total_end_time))

        if not os.path.exists(self.pre_recall_f1_path):
            os.makedirs(self.pre_recall_f1_path)

        if not os.path.exists(self.confusion_path):
            os.makedirs(self.confusion_path)

        if not os.path.exists(self.AUROC_path):
            os.makedirs(self.AUROC_path)

            # precision, recall, f1-score 저장 / to_csv(경로+csv파일명)
        Perform_Result = np.array(Perform_Result)
        df_1 = pd.DataFrame(Perform_Result)
        df_1.to_csv(os.path.join(self.pre_recall_f1_path, self.csv_name), index=False, header=False)

        # confusion matrix 저장
        Confusion_Result = np.array(Confusion_Result)
        Confusion_Result = Confusion_Result.reshape((-1, 7))
        df_2 = pd.DataFrame(Confusion_Result)
        df_2.to_csv(os.path.join(self.confusion_path, self.csv_name), index=False, header=False)

        # AUROC 저장
        AUROC_Result = np.array(AUROC_Result)
        df_3 = pd.DataFrame(AUROC_Result)
        df_3.to_csv(os.path.join(self.AUROC_path, self.csv_name), index=False, header=False)


'#plot 용'
class CGAN_plt:
    def __init__(self, exper_num_, mj_num, s_mi_num, w_mi_num,
                 cgan_batch, cgan_lr, cgan_epochs):

        self.exper_num_ = exper_num_                                            # exper_num_ = 전체 실험 횟수
        self.Tr_Te_ratio = 7
        self.data_path = 'D:\\Data\\signal_data\\array\\normalization\\10240'
        self.mj_num = mj_num
        self.s_mi_num = s_mi_num
        self.w_mi_num = w_mi_num
        self.cgan_batch = cgan_batch
        self.cgan_lr = cgan_lr
        self.cgan_epochs = cgan_epochs
        self.cgan_dir = 'C:\\Users\\com\\Desktop\\pytorch\\model\\save\\CGAN'
        self.plt_dir = 'C:\\Users\\com\\Desktop\\pytorch\\plot\\cgan\\augmentation'           # plot 상위 경로

    def Run(self, model_name, fig_name):

        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        G = model.Generator2().to(device)
        D = model.Discriminator2().to(device)

        for exper_num in range(self.exper_num_):
            self.generator = f'{model_name}_{exper_num +1}.pth'
            self.fig = f'{fig_name}_{exper_num + 1}.png'  # figure name

            exper_start_time = time.time()

            print(f'{exper_num + 1}번째 {model_name} 실험 진행 중입니다 ===========================================================')

            '#1 Sampling dataset'
            Tr_x, Tr_y, Te_x, Te_y = util.Data_sampling(self.Tr_Te_ratio, self.data_path, self.mj_num, self.s_mi_num,
                                                        self.w_mi_num)

            '#2 CGAN train'
            tr.CGAN_train(Tr_x, Tr_y, self.cgan_batch, G, D, self.cgan_epochs, device, self.cgan_dir, self.generator)

            '#3 Oversampling'
            g_x1, g_y1 = over.Oversamp_signal(G, device, self.cgan_dir, self.generator, generated_num=3500, class_condition=1)
            g_x2, g_y2 = over.Oversamp_signal(G, device, self.cgan_dir, self.generator, generated_num=3500, class_condition=2)
            g_x3, g_y3 = over.Oversamp_signal(G, device, self.cgan_dir, self.generator, generated_num=3500, class_condition=3)
            g_x4, g_y4 = over.Oversamp_signal(G, device, self.cgan_dir, self.generator, generated_num=3500, class_condition=4)
            g_x5, g_y5 = over.Oversamp_signal(G, device, self.cgan_dir, self.generator, generated_num=3500, class_condition=5)
            g_x6, g_y6 = over.Oversamp_signal(G, device, self.cgan_dir, self.generator, generated_num=3500, class_condition=6)

            Sum_Train_x = np.concatenate((Tr_x, g_x1, g_x2, g_x3, g_x4, g_x5, g_x6))
            Sum_Train_y = np.concatenate((Tr_y, g_y1, g_y2, g_y3, g_y4, g_y5, g_y6 ))

            '#4 Original space에서 (train+생성된 데이터)의 분포 plot'
            colors = ['r', 'g', 'b', 'c', 'm', 'y', 'k']

            tsne = TSNE(n_components=2, random_state=42, perplexity=30, n_iter=1000)
            Sum_Train_x_reduced = tsne.fit_transform(Sum_Train_x)

            plt.ioff()

            plt.figure(figsize=(12, 10), dpi=200)
            for class_id in np.unique(Sum_Train_y):
                class_points = Sum_Train_x_reduced[Sum_Train_y == class_id]  # 해당 클래스 데이터
                plt.scatter(
                    class_points[:, 0],  # t-SNE 1축
                    class_points[:, 1],  # t-SNE 2축
                    # label=class_names[class_id],  # 범례로 표시할 클래스 이름
                    alpha=0.7,  # 투명도
                    c=colors[class_id],
                    s=5)  # 포인트 크기

            plt_path = os.path.join(self.plt_dir, self.fig)

            plt.savefig(plt_path)
            plt.close()

            total_end_time = time.time() - exper_start_time
            print('1회 실험 소요된 시간 ... : {:.2f}'.format(total_end_time))
