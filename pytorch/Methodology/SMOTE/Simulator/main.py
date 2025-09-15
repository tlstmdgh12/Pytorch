import os
import torch
import time
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader
import SMOTE.Simulator.utils as util
import SMOTE.Simulator.models as model
import SMOTE.Simulator.train as tr
import SMOTE.Simulator.oversampling as over


class SMOTE_MLP:
    def __init__(self, exper_num_, mj_num, s_mi_num, w_mi_num, k, generated_num,
                 cls_lr, cls_ep, csv_name):

        self.exper_num_ = exper_num_
        self.Tr_Te_ratio = 7
        self.data_path = 'D:\\Data\\signal_data\\array\\normalization\\10240'
        self.mj_num = mj_num
        self.s_mi_num = s_mi_num
        self.w_mi_num = w_mi_num
        self.k = k
        self.generated_num = generated_num
        self.cls_lr = cls_lr
        self.cls_ep = cls_ep
        self.pre_recall_f1_path = 'C:\\Users\\com\\Desktop\\pytorch\\save_performance\\SMOTE\\simulator\\pre_recall_f1'
        self.confusion_path = 'C:\\Users\\com\\Desktop\\pytorch\\save_performance\\SMOTE\\simulator\\confusion'
        self.AUROC_path = 'C:\\Users\\com\\Desktop\\pytorch\\save_performance\\SMOTE\\simulator\\AUROC'
        self.csv_name = csv_name

    def Run(self):
        Perform_Result = []
        Confusion_Result = []
        AUROC_Result = []

        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        for exper_num in range(self.exper_num_):

            exper_start_time = time.time()

            print(exper_num + 1, "번째 기본_S_SMOTE 현재 실험 진행중입니다 ==============================================================")

            '#1 Sampling dataset'
            Tr_x, Tr_y, Te_x, Te_y = util.Data_sampling(self.Tr_Te_ratio, self.data_path, self.mj_num, self.s_mi_num,
                                                        self.w_mi_num)

            '#2 Generated data - by SMOTE'
            labels = [0, 1, 2, 3, 4, 5, 6]
            label_num = []

            generated_x = []
            generated_y = []

            for i in range(len(labels)):
                label = np.where(Tr_y == labels[i])
                num = len(label[0])
                label_num.append(num)

            for i in range(1, len(labels)):
                xclass, yclass = over.Get_minor_class(Tr_x, Tr_y, i)
                xsamp, ysamp = over.G_SM1(xclass, yclass, self.k, self.generated_num, i)
                ysamp = np.array(ysamp)

                generated_x.append(xsamp)
                generated_y.append(ysamp)

            G_x = np.vstack(generated_x)
            G_y = np.hstack(generated_y)

            # augmentation
            Sum_Train_x = np.concatenate((Tr_x, G_x))
            Sum_Train_y = np.concatenate((Tr_y, G_y))

            '#3-1 classification perform check - MLP'
            # data_loader
            cls_trainset = tr.Custom_data(Sum_Train_x, Sum_Train_y)
            cls_trainloader = DataLoader(cls_trainset, batch_size=64, shuffle=True)

            cls_testset = tr.Custom_data(Te_x, Te_y)
            cls_testloader = DataLoader(cls_testset, batch_size=32, shuffle=True)

            # MLP 구조 불러오기
            Classifier_ = model.Classifier().to(device)

            confusion, precision, recall, f1 = tr.Pre_recall_f1(cls_trainloader, cls_testloader,
                                                                 Classifier_, device, self.cls_lr, self.cls_ep)

            perform = [precision, recall, f1]

            Perform_Result.append(perform)
            Confusion_Result.append(confusion)

            '#3-2 AUROC'
            auroc = tr.AUROC(Sum_Train_x, Sum_Train_y, Te_x, Te_y)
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

