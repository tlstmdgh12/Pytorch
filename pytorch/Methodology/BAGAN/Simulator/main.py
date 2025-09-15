import os
import torch
import time
import numpy as np
import pandas as pd
import pytorch.Methodology.BAGAN.Simulator.model as model
import pytorch.Methodology.BAGAN.Simulator.oversampling as over
import pytorch.Methodology.BAGAN.Simulator.utils as util
import pytorch.Methodology.BAGAN.Simulator.train as tr
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix,f1_score,roc_auc_score

'''
BAGAN 설명

1. 방법
VAE + GAN 기반의 데이터 생성 모델

2. 학습 과정

1)VAE 학습 -> 2)GAN 초기화 -> 3)GAN 학습

1)VAE 학습
클래스 별 latent space를 다변량 정규 분포로 학습
이를 GAN의 클래스 별 latent vector 생성에 활용

2)GAN 초기화
GAN의 효율적 학습을 위해 VAE 가중치 활용


'''

class BAGAN_MLP:
    def __init__(self, exper_num_, mj_num, s_mi_num, w_mi_num,
                 vae_batch, vae_lr, vae_ep,
                 gan_batch, gan_lr, gan_ep,
                 cls_lr, cls_ep, csv_name):

        self.exper_num_ = exper_num_
        self.Tr_Te_ratio = 7
        self.data_path = 'E:\\Bearing\\Data\\signal_data\\array\\normalization\\10240'
        self.mj_num = mj_num
        self.s_mi_num = s_mi_num
        self.w_mi_num = w_mi_num
        self.vae_batch = vae_batch      #vae = BAGAN pre-training
        self.vae_lr = vae_lr
        self.vae_ep = vae_ep
        self.gan_batch = gan_batch
        self.gan_lr = gan_lr
        self.gan_ep = gan_ep
        self.enc_dec_dir = 'C:\\Users\\신승호\\Desktop\\save_path\\model\\save\\BAGAN'
        self.distribution_dir = 'C:\\Users\\신승호\\Desktop\\save_path\\model\\save\\BAGAN'
        self.cls_lr = cls_lr
        self.cls_ep = cls_ep
        self.pre_recall_f1_path = 'C:\\Users\\신승호\\Desktop\\save_path\\save_performance\\BAGAN\\Simulator\\pre_recall_f1'
        self.confusion_path = 'C:\\Users\\신승호\\Desktop\\save_path\\save_performance\\BAGAN\\Simulator\\confusion'
        self.AUROC_path = 'C:\\Users\\신승호\\Desktop\\save_path\\save_performance\\BAGAN\\Simulator\\AUROC'
        self.csv_name = csv_name

    def Run(self, model_name):
        Perform_Result = []
        Confusion_Result = []
        AUROC_Result = []

        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        Enc = model.Encoder().to(device)
        Dec = model.Decoder().to(device)

        for exper_num in range(self.exper_num_):
            self.enc = f'enc_{exper_num +1}.pth'                    # vae의 enc
            self.dec = f'dec_{exper_num +1}.pth'                    # vae의 enc
            self.generator = f'bagan_generator_{exper_num+1}.pth'   # bagan의 generator

            exper_start_time = time.time()

            print(f'{exper_num + 1}번째 {model_name} 실험 진행 중입니다 ===========================================================')

            '#1 Sampling dataset'
            Tr_x, Tr_y, Te_x, Te_y = util.Data_sampling(self.Tr_Te_ratio, self.data_path, self.mj_num, self.s_mi_num,
                                                        self.w_mi_num)

            # trainset = tr.Custom_data(Tr_x, Tr_y)
            # trainloader = DataLoader(trainset, batch_size=self.deep_batch, shuffle=True)

            '#2 DeepSMOTE train'
            tr.VAE_train(Tr_x, Tr_y, Enc, Dec, device, self.vae_batch, self.vae_lr, self.vae_ep,
                         self.enc_dec_dir, self.enc, self.dec)

            tr.distribution_save(Tr_x, Tr_y, self.vae_batch, Enc, self.enc_dec_dir, self.enc, device, self.distribution_dir, epsilon=1e-5)

            tr.GAN_train(Tr_x, Tr_y, Enc, device, self.enc_dec_dir, self.enc, self.dec,
                         self.gan_batch, self.gan_lr, self.gan_ep, self.distribution_dir, self.generator, num_classes=7)

            '#3 Oversampling'
            g_x1, g_y1 = over.oversampling(self.distribution_dir, device, self.enc_dec_dir, self.generator, generated_num=9, class_range=[1, 2, 3, 4, 5, 6])
            g_x2, g_y2 = over.oversampling(self.distribution_dir, device, self.enc_dec_dir, self.generator, generated_num=9, class_range=[1, 2, 3, 4, 5, 6])
            g_x3, g_y3 = over.oversampling(self.distribution_dir, device, self.enc_dec_dir, self.generator, generated_num=9, class_range=[1, 2, 3, 4, 5, 6])
            g_x4, g_y4 = over.oversampling(self.distribution_dir, device, self.enc_dec_dir, self.generator, generated_num=9, class_range=[1, 2, 3, 4, 5, 6])

            g_x, g_y = np.concatenate((g_x1, g_x2, g_x3, g_x4)), np.concatenate((g_y1, g_y2, g_y3, g_y4))

            # augmentation
            Sum_Train_x = np.concatenate((Tr_x, g_x))
            Sum_Train_y = np.concatenate((Tr_y, g_y))

            '#4-1 classification perform check - MLP'
            cls_trainset = tr.Custom_data(Sum_Train_x, Sum_Train_y)
            cls_trainloader = DataLoader(cls_trainset, batch_size=64, shuffle=True)

            cls_testset = tr.Custom_data(Te_x, Te_y)
            cls_testloader = DataLoader(cls_testset, batch_size=32, shuffle=True)

            # 분류 모델 불러오기
            Classifier_ = model.Classifier().to(device)

            confusion, precision, recall, f1 = tr.Pre_recall_f1(cls_trainloader, cls_testloader,
                                                                 Classifier_, device, self.cls_lr, self.cls_ep)

            perform = [precision, recall, f1]

            Perform_Result.append(perform)
            Confusion_Result.append(confusion)

            '#5-2 AUROC'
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
