import model.structure.CNN as Cnn
import model.structure.DeepSMOTE_CNN as Deep_cnn
import load.Data_load as load
import pandas as pd
import collections
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset
import numpy as np
from sklearn.neighbors import NearestNeighbors
from torchsummary import summary
import time
import os
import warnings
import gc
gc.collect()
torch.cuda.empty_cache() #gpu 캐시 데이터 삭제 - gpu out-of-memory 해결
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
warnings.filterwarnings('always')

'##실험 1회 소요시간 대략 30분 #############################################################################################'


def DeepSMOTE_CNN_experiment_S(Major_x,Major_y,S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y,device,exper_epoch,k):
    total_start_time = time.time()

    Perform_Result = []
    Confusion_Result = []

    encoder = Deep_cnn.Encoder().to(device)
    decoder = Deep_cnn.Decoder().to(device)

    for i in range(exper_epoch):
        print(i + 1, " 번째 S_ DeepSMOTE_CNN 현재 실험 진행중입니다 ==============================================================")

        '#1 Deepsmote Train ----------------------------------------------------------------------------------------------------'

        # 데이터 셔플
        np.random.shuffle(Major_x)

        Train_x, Train_y, Test_x, Test_y = Cnn.One_all_data_split(Major_x, Major_y, S_Minor_x, S_Minor_y, W_Minor_x, W_Minor_y, 7, 7, 1)

        trainset, train_loader = Cnn.OneD_Data_trainloader(Train_x, Train_y, 32, 1)

        ## CNN 모델 pre_traind
        # Deep_cnn.CNN_Train_save(train_loader, 0.0005, 13)

        # Cost-sensitive CNN 모델 pre_traind
        Deep_cnn.Cost_CNN_Train_save(train_loader, 0.0005, 13)

        # DeepSMOTE fine-tunning
        Deep_cnn.DeepSMOTE_train(encoder, decoder, 0.0005, 141, 32, Train_x,Train_y, train_loader, 0.8)


        '#2 Augmentation(by deepsmote) ---------------------------------------------------------------------------------'

        # 클래스 별로 전체 train data를 한번에 input으로 하여 데이터 generate 진행
        G_x1, G_y1 = Deep_cnn.Agumentation(encoder, decoder, Train_x, Train_y, 'enc_140.pth', 'dec_140.pth', 1200,k)
        G_x2, G_y2 = Deep_cnn.Agumentation(encoder, decoder, Train_x, Train_y, 'enc_140.pth', 'dec_140.pth', 1200,k)
        G_x3, G_y3 = Deep_cnn.Agumentation(encoder, decoder, Train_x, Train_y, 'enc_140.pth', 'dec_140.pth', 1200,k)
        G_x4, G_y4 = Deep_cnn.Agumentation(encoder, decoder, Train_x, Train_y, 'enc_140.pth', 'dec_140.pth', 1100,k)

        G_x = np.concatenate((G_x1, G_x2, G_x3, G_x4))
        G_y = np.concatenate((G_y1, G_y2, G_y3, G_y4))

        # augmentation
        Sum_Train_x = np.concatenate((Train_x, G_x))
        Sum_Train_y = np.concatenate((Train_y, G_y))


        '#3 분류 성능 체크 -------------------------------------------------------------------------------------------------------------'

        # Classification용 Data loader
        train_loader, test_loader = Cnn.OneD_Data_loader(Sum_Train_x, Sum_Train_y, Test_x, Test_y, 64, 32, 1)

        # CNN 구조 불러오기
        cnn = Cnn.OneD_CNN_first().to(device)

        # CNN Train ~ eval 까지 한번에
        confusion, precision, recall, f1 = Cnn.train_eval(train_loader, test_loader, cnn, 1e-4, 30)

        perform = [precision, recall, f1]

        Perform_Result.append(perform)
        Confusion_Result.append(confusion)

    # presicison, recall, f1 저장
    Perform_Result = np.array(Perform_Result)
    df_1 = pd.DataFrame(Perform_Result)
    df_1.to_csv('C:/Users/com/Desktop/pytorch/save_performance/DeepSMOTE_CNN/precision_recall_f1/Deep_CNN_perform_S_epoch140.csv',
                index=False, header=False)

    # confusion matrix 저장
    Confusion_Result = np.array(Confusion_Result)
    Confusion_Result = Confusion_Result.reshape((-1, 7))
    df_2 = pd.DataFrame(Confusion_Result)
    df_2.to_csv('C:/Users/com/Desktop/pytorch/save_performance/DeepSMOTE_CNN/confusion/Deep_CNN_confusion_S_epoch140.csv',
                index=False, header=False)

    total_test_time = time.time() - total_start_time
    print('총 실험 소요된 시간 ... : {:.2f}'.format(total_test_time))

    return Perform_Result, Confusion_Result

def DeepSMOTE_CNN_experiment_M(Major_x,Major_y,S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y,device,exper_epoch,k):
    total_start_time = time.time()

    Perform_Result = []
    Confusion_Result = []

    encoder = Deep_cnn.Encoder().to(device)
    decoder = Deep_cnn.Decoder().to(device)

    for i in range(exper_epoch):
        print(i + 1, " 번째 M_ DeepSMOTE_CNN 현재 실험 진행중입니다 ==============================================================")

        '#1 Deepsmote Train ----------------------------------------------------------------------------------------------------'

        # 데이터 불러오기
        np.random.shuffle(Major_x)

        Train_x, Train_y, Test_x, Test_y = Cnn.One_all_data_split(Major_x, Major_y, S_Minor_x, S_Minor_y, W_Minor_x, W_Minor_y, 7, 7, 1)

        trainset, train_loader = Cnn.OneD_Data_trainloader(Train_x, Train_y, 32, 1)

        # CNN 모델 pre_traind
        # Deep_cnn.CNN_Train_save(train_loader, 0.0005, 21)

        # Cost-sensitive CNN 모델 pre_traind
        Deep_cnn.Cost_CNN_Train_save(train_loader, 0.0005, 13)

        # DeepSMOTE fine-tunning
        Deep_cnn.DeepSMOTE_train(encoder, decoder, 0.0005, 141, 32, Train_x,Train_y, train_loader, 0.8)


        '#2 Augmentation(by deepsmote) ---------------------------------------------------------------------------------'

        # 클래스 별로 전체 train data를 한번에 input으로 하여 데이터 generate 진행
        G_x1, G_y1 = Deep_cnn.Agumentation(encoder, decoder, Train_x, Train_y, 'enc_140.pth', 'dec_140.pth', 1200,k)
        G_x2, G_y2 = Deep_cnn.Agumentation(encoder, decoder, Train_x, Train_y, 'enc_140.pth', 'dec_140.pth', 1200,k)
        G_x3, G_y3 = Deep_cnn.Agumentation(encoder, decoder, Train_x, Train_y, 'enc_140.pth', 'dec_140.pth', 1200,k)
        G_x4, G_y4 = Deep_cnn.Agumentation(encoder, decoder, Train_x, Train_y, 'enc_140.pth', 'dec_140.pth', 1100,k)

        G_x = np.concatenate((G_x1, G_x2, G_x3, G_x4))
        G_y = np.concatenate((G_y1, G_y2, G_y3, G_y4))

        # augmentation
        Sum_Train_x = np.concatenate((Train_x, G_x))
        Sum_Train_y = np.concatenate((Train_y, G_y))


        '#3 분류 성능 체크 -------------------------------------------------------------------------------------------------------------'

        # Classification용 Data loader
        train_loader, test_loader = Cnn.OneD_Data_loader(Sum_Train_x, Sum_Train_y, Test_x, Test_y, 64, 32, 1)

        # CNN 구조 불러오기
        cnn = Cnn.OneD_CNN_first().to(device)

        # CNN Train ~ eval 까지 한번에
        confusion, precision, recall, f1 = Cnn.train_eval(train_loader, test_loader, cnn, 1e-4, 30)

        perform = [precision, recall, f1]

        Perform_Result.append(perform)
        Confusion_Result.append(confusion)

    # presicison, recall, f1 저장
    Perform_Result = np.array(Perform_Result)
    df_1 = pd.DataFrame(Perform_Result)
    df_1.to_csv('C:/Users/com/Desktop/pytorch/save_performance/DeepSMOTE_CNN/precision_recall_f1/Deep_CNN_perform_M_epoch140.csv',
                index=False, header=False)

    # confusion matrix 저장
    Confusion_Result = np.array(Confusion_Result)
    Confusion_Result = Confusion_Result.reshape((-1, 7))
    df_2 = pd.DataFrame(Confusion_Result)
    df_2.to_csv('C:/Users/com/Desktop/pytorch/save_performance/DeepSMOTE_CNN/confusion/Deep_CNN_confusion_M_epoch140.csv',
                index=False, header=False)

    total_test_time = time.time() - total_start_time
    print('총 실험 소요된 시간 ... : {:.2f}'.format(total_test_time))

    return Perform_Result, Confusion_Result

def DeepSMOTE_CNN_experiment_W(Major_x,Major_y,S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y,device,exper_epoch,k):
    total_start_time = time.time()

    Perform_Result = []
    Confusion_Result = []

    encoder = Deep_cnn.Encoder().to(device)
    decoder = Deep_cnn.Decoder().to(device)

    for i in range(exper_epoch):
        print(i + 1, " 번째 W_ DeepSMOTE_CNN 현재 실험 진행중입니다 ==============================================================")

        '#1 Deepsmote Train ----------------------------------------------------------------------------------------------------'

        # 데이터 불러오기
        np.random.shuffle(Major_x)

        Train_x, Train_y, Test_x, Test_y = Cnn.One_all_data_split(Major_x, Major_y, S_Minor_x, S_Minor_y, W_Minor_x, W_Minor_y, 7, 7, 1)

        trainset, train_loader = Cnn.OneD_Data_trainloader(Train_x, Train_y, 32, 1)

        # CNN 모델 pre_traind
        # Deep_cnn.CNN_Train_save(train_loader, 0.0005, 21)

        # Cost-sensitive CNN 모델 pre_traind
        Deep_cnn.Cost_CNN_Train_save(train_loader, 0.0005, 13)

        # DeepSMOTE fine-tunning
        Deep_cnn.DeepSMOTE_train(encoder, decoder, 0.0005, 141, 32, Train_x,Train_y, train_loader, 0.8)


        '#2 Augmentation(by deepsmote) ---------------------------------------------------------------------------------'

        # 클래스 별로 전체 train data를 한번에 input으로 하여 데이터 generate 진행
        G_x1, G_y1 = Deep_cnn.Agumentation(encoder, decoder, Train_x, Train_y, 'enc_140.pth', 'dec_140.pth', 1200,k)
        G_x2, G_y2 = Deep_cnn.Agumentation(encoder, decoder, Train_x, Train_y, 'enc_140.pth', 'dec_140.pth', 1200,k)
        G_x3, G_y3 = Deep_cnn.Agumentation(encoder, decoder, Train_x, Train_y, 'enc_140.pth', 'dec_140.pth', 1200,k)
        G_x4, G_y4 = Deep_cnn.Agumentation(encoder, decoder, Train_x, Train_y, 'enc_140.pth', 'dec_140.pth', 1100,k)

        G_x = np.concatenate((G_x1, G_x2, G_x3, G_x4))
        G_y = np.concatenate((G_y1, G_y2, G_y3, G_y4))

        # augmentation
        Sum_Train_x = np.concatenate((Train_x, G_x))
        Sum_Train_y = np.concatenate((Train_y, G_y))


        '#3 분류 성능 체크 -------------------------------------------------------------------------------------------------------------'

        # Classification용 Data loader
        train_loader, test_loader = Cnn.OneD_Data_loader(Sum_Train_x, Sum_Train_y, Test_x, Test_y, 64, 32, 1)

        # CNN 구조 불러오기
        cnn = Cnn.OneD_CNN_first().to(device)

        # CNN Train ~ eval 까지 한번에
        confusion, precision, recall, f1 = Cnn.train_eval(train_loader, test_loader, cnn, 1e-4, 30)

        perform = [precision, recall, f1]

        Perform_Result.append(perform)
        Confusion_Result.append(confusion)

    # presicison, recall, f1 저장
    Perform_Result = np.array(Perform_Result)
    df_1 = pd.DataFrame(Perform_Result)
    df_1.to_csv('C:/Users/com/Desktop/pytorch/save_performance/DeepSMOTE_CNN/precision_recall_f1/Deep_CNN_perform_W_epoch140.csv',
                index=False, header=False)

    # confusion matrix 저장
    Confusion_Result = np.array(Confusion_Result)
    Confusion_Result = Confusion_Result.reshape((-1, 7))
    df_2 = pd.DataFrame(Confusion_Result)
    df_2.to_csv('C:/Users/com/Desktop/pytorch/save_performance/DeepSMOTE_CNN/confusion/Deep_CNN_confusion_W_epoch140.csv',
                index=False, header=False)

    total_test_time = time.time() - total_start_time
    print('총 실험 소요된 시간 ... : {:.2f}'.format(total_test_time))

    return Perform_Result, Confusion_Result


'S action -------------------------------------------------------------------------------------------------------------'
Major_x,Major_y=load.ONE_sample_Read('D:/Data/signal_data/array/normalization/10240')

Major_x = Major_x[:4800]
Major_y = Major_y[:4800]

# minor 로드 / sample 갯수 10240 - (4850/3000), 5120 - (9700/6000), 2560 -(19400/12000)
S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y=load.ONE_mi_sample_Read('D:/Data/signal_data/csv/normalization/10240',1,48,48*2,10240,42) #97,3

Perform_Result_S,Confusion_Result_S = DeepSMOTE_CNN_experiment_S(Major_x,Major_y,S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y,device,15,k=5)


'M action --------------------------------------------------------------------------------------------------------------'
Major_x,Major_y=load.ONE_sample_Read('D:/Data/signal_data/array/normalization/10240')

Major_x = Major_x[:4800]
Major_y = Major_y[:4800]

# minor 로드 / sample 갯수 10240 - (4850/3000), 5120 - (9700/6000), 2560 -(19400/12000)
S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y=load.ONE_mi_sample_Read('D:/Data/signal_data/csv/normalization/10240',48,64,64*2,10240,42) #97,3

Perform_Result_S,Confusion_Result_S = DeepSMOTE_CNN_experiment_M(Major_x,Major_y,S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y,device,15,k=5)


'W action --------------------------------------------------------------------------------------------------------------'
Major_x,Major_y=load.ONE_sample_Read('D:/Data/signal_data/array/normalization/10240')

Major_x = Major_x[:4800]
Major_y = Major_y[:4800]

# minor 로드 / sample 갯수 10240 - (4850/3000), 5120 - (9700/6000), 2560 -(19400/12000)
S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y=load.ONE_mi_sample_Read('D:/Data/signal_data/csv/normalization/10240',48,96,96*2,10240,42) #97,3

Perform_Result_S,Confusion_Result_S = DeepSMOTE_CNN_experiment_W(Major_x,Major_y,S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y,device,15,k=5)

























