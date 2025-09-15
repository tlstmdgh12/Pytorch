import torch
import torch.nn as nn
import torch.optim as optim
import model.structure.CNN as Cnn
import load.Data_load as load
import numpy as np
import pandas as pd
import csv
import math
import time
from matplotlib import pyplot as plt
from sklearn.metrics import accuracy_score, f1_score,precision_score, recall_score, confusion_matrix
torch.cuda.empty_cache() #gpu 캐시 데이터 삭제 - gpu out-of-memory 해결
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

'data load -------------------------------------------------------------------------------------------------------------'
# total_start_time = time.time()
#
# # major 로드 / 10240 - 총 4800개
# Major_x,Major_y=load.ONE_sample_Read('D:/Data/signal_data/array/normalization/10240')
#
# Major_x = Major_x[:4800]
# Major_y = Major_y[:4800]
#
# # minor 로드 / sample 갯수 10240 - (4850/3000), 5120 - (9700/6000), 2560 -(19400/12000)
# S_Minor_x, S_Minor_y, W_Minor_x, W_Minor_y = load.ONE_mi_sample_Read('D:/Data/signal_data/csv/normalization/10240',1,64,64*2,10240,42)  # 97,3

#G로 생성한 minor load
def G_load_s(i):
    G_SB_x = np.load('D:/Data/signal_data/array/generated/medium_imbalance/bagan/SB/G_x.npy')[:i]
    G_SB_y = np.load('D:/Data/signal_data/array/generated/medium_imbalance/bagan/SB/G_y.npy')[:i]

    G_SI_x = np.load('D:/Data/signal_data/array/generated/medium_imbalance/bagan/SI/G_x.npy')[:i]
    G_SI_y = np.load('D:/Data/signal_data/array/generated/medium_imbalance/bagan/SI/G_y.npy')[:i]

    G_SOD_x = np.load('D:/Data/signal_data/array/generated/medium_imbalance/bagan/SOD/G_x.npy')[:i]
    G_SOD_y = np.load('D:/Data/signal_data/array/generated/medium_imbalance/bagan/SOD/G_y.npy')[:i]

    G_WB_x = np.load('D:/Data/signal_data/array/generated/medium_imbalance/bagan/WB/G_x.npy')[:i]
    G_WB_y = np.load('D:/Data/signal_data/array/generated/medium_imbalance/bagan/WB/G_y.npy')[:i]

    G_WI_x = np.load('D:/Data/signal_data/array/generated/medium_imbalance/bagan/WI/G_x.npy')[:i]
    G_WI_y = np.load('D:/Data/signal_data/array/generated/medium_imbalance/bagan/WI/G_y.npy')[:i]

    G_WOD_x = np.load('D:/Data/signal_data/array/generated/medium_imbalance/bagan/WOD/G_x.npy')[:i]
    G_WOD_y = np.load('D:/Data/signal_data/array/generated/medium_imbalance/bagan/WOD/G_y.npy')[:i]

    return G_SB_x, G_SB_y, G_SI_x, G_SI_y, G_SOD_x, G_SOD_y, G_WB_x, G_WB_y, G_WI_x, G_WI_y, G_WOD_x, G_WOD_y
def G_load_m(i):
    G_SB_x = np.load('D:/Data/signal_data/array/generated/medium_imbalance/bagan/SB/G_x.npy')[:i]
    G_SB_y = np.load('D:/Data/signal_data/array/generated/medium_imbalance/bagan/SB/G_y.npy')[:i]

    G_SI_x = np.load('D:/Data/signal_data/array/generated/medium_imbalance/bagan/SI/G_x.npy')[:i]
    G_SI_y = np.load('D:/Data/signal_data/array/generated/medium_imbalance/bagan/SI/G_y.npy')[:i]

    G_SOD_x = np.load('D:/Data/signal_data/array/generated/medium_imbalance/bagan/SOD/G_x.npy')[:i]
    G_SOD_y = np.load('D:/Data/signal_data/array/generated/medium_imbalance/bagan/SOD/G_y.npy')[:i]

    G_WB_x = np.load('D:/Data/signal_data/array/generated/medium_imbalance/bagan/WB/G_x.npy')[:i]
    G_WB_y = np.load('D:/Data/signal_data/array/generated/medium_imbalance/bagan/WB/G_y.npy')[:i]

    G_WI_x = np.load('D:/Data/signal_data/array/generated/medium_imbalance/bagan/WI/G_x.npy')[:i]
    G_WI_y = np.load('D:/Data/signal_data/array/generated/medium_imbalance/bagan/WI/G_y.npy')[:i]

    G_WOD_x = np.load('D:/Data/signal_data/array/generated/medium_imbalance/bagan/WOD/G_x.npy')[:i]
    G_WOD_y = np.load('D:/Data/signal_data/array/generated/medium_imbalance/bagan/WOD/G_y.npy')[:i]

    return G_SB_x, G_SB_y, G_SI_x, G_SI_y, G_SOD_x, G_SOD_y, G_WB_x, G_WB_y, G_WI_x, G_WI_y, G_WOD_x, G_WOD_y
def G_load_w(i):
    G_SB_x = np.load('D:/Data/signal_data/array/generated/medium_imbalance/bagan/SB/G_x.npy')[:i]
    G_SB_y = np.load('D:/Data/signal_data/array/generated/medium_imbalance/bagan/SB/G_y.npy')[:i]

    G_SI_x = np.load('D:/Data/signal_data/array/generated/medium_imbalance/bagan/SI/G_x.npy')[:i]
    G_SI_y = np.load('D:/Data/signal_data/array/generated/medium_imbalance/bagan/SI/G_y.npy')[:i]

    G_SOD_x = np.load('D:/Data/signal_data/array/generated/medium_imbalance/bagan/SOD/G_x.npy')[:i]
    G_SOD_y = np.load('D:/Data/signal_data/array/generated/medium_imbalance/bagan/SOD/G_y.npy')[:i]

    G_WB_x = np.load('D:/Data/signal_data/array/generated/medium_imbalance/bagan/WB/G_x.npy')[:i]
    G_WB_y = np.load('D:/Data/signal_data/array/generated/medium_imbalance/bagan/WB/G_y.npy')[:i]

    G_WI_x = np.load('D:/Data/signal_data/array/generated/medium_imbalance/bagan/WI/G_x.npy')[:i]
    G_WI_y = np.load('D:/Data/signal_data/array/generated/medium_imbalance/bagan/WI/G_y.npy')[:i]

    G_WOD_x = np.load('D:/Data/signal_data/array/generated/medium_imbalance/bagan/WOD/G_x.npy')[:i]
    G_WOD_y = np.load('D:/Data/signal_data/array/generated/medium_imbalance/bagan/WOD/G_y.npy')[:i]

    return G_SB_x, G_SB_y, G_SI_x, G_SI_y, G_SOD_x, G_SOD_y, G_WB_x, G_WB_y, G_WI_x, G_WI_y, G_WOD_x, G_WOD_y

def BAGAN_experiment_S(Major_x,Major_y,S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y,device,exper_epoch):
    # total_start_time = time.time()

    Experiment_Result = []
    Confusion_Result = []

    'Generated data load ---------------------------------------------------------------------------------------------------------'

    G_SB_x, G_SB_y, G_SI_x, G_SI_y, G_SOD_x, G_SOD_y, G_WB_x, G_WB_y, G_WI_x, G_WI_y, G_WOD_x, G_WOD_y = G_load_s(4800)

    for i in range(exper_epoch):

        print(i+1, "_번째 BAGAN 현재 실험 진행중입니다 ==============================================================")

        # 각 major,minor train,test 비율, 시간(초)
        Train_x,Train_y,Test_x,Test_y = Cnn.One_all_data_split(Major_x,Major_y,S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y,7,7,1) #50,1

        # g로 생성된 넘파이 파일 로드

        #augmentation
        Sum_Train_x = np.concatenate((Train_x, G_SB_x,G_SI_x,G_SOD_x,G_WB_x,G_WI_x,G_WOD_x))
        Sum_Train_y = np.concatenate((Train_y, G_SB_y,G_SI_y,G_SOD_y,G_WB_y,G_WI_y,G_WOD_y))

        #data_loader
        trainset,testset,train_loader,test_loader = Cnn.OneD_Data_loader(Sum_Train_x,Sum_Train_y,Test_x,Test_y,64,32,1)

        'Action ----------------------------------------------------------------------------------------------------------------'
        # CNN 구조 불러오기
        cnn = Cnn.OneD_CNN_first().to(device)

        # Train ~ eval 까지 한번에
        confusion,precision, recall, f1 = Cnn.train_eval(train_loader, test_loader,cnn,1e-4,40)

        perform = [precision, recall, f1]

        Experiment_Result.append(perform)
        Confusion_Result.append(confusion)

        # 'Save perform ----------------------------------------------------------------------------------------------------------'
        # #confusion_matrix 저장
        # df = pd.DataFrame(confusion)
        # df.to_csv('C:/Users/com/Desktop/pytorch/save_performance/confusion/confusion5.csv',index=False,header =False)
        #
        #
        # with open("C:/Users/com/Desktop/pytorch/save_performance/precision_recall_f1/action5.csv", 'w') as file:
        #     writer = csv.writer(file)
        #     writer.writerow(perform)

        # total_test_time = time.time() - total_start_time
        # print('총 실험 소요된 시간 ... : {:.2f}'.format(total_test_time))

    # presicison, recall, f1 저장
    Experiment_Result = np.array(Experiment_Result)
    df_1 = pd.DataFrame(Experiment_Result)
    df_1.to_csv('C:/Users/com/Desktop/pytorch/save_performance/bagan/precision_recall_f1/BAGAN_perform(S).csv', index=False, header=False)

    # confusion matrix 저장
    Confusion_Result = np.array(Confusion_Result)
    Confusion_Result = Confusion_Result.reshape((-1, 7))
    df_2 = pd.DataFrame(Confusion_Result)
    df_2.to_csv('C:/Users/com/Desktop/pytorch/save_performance/bagan/confusion/BAGAN_confusion_matrix(S).csv', index=False, header=False)

    return Experiment_Result,Confusion_Result
def BAGAN_experiment_M(Major_x,Major_y,S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y,device,exper_epoch):
    # total_start_time = time.time()

    Experiment_Result = []
    Confusion_Result = []

    'Generated data load ---------------------------------------------------------------------------------------------------------'

    G_SB_x, G_SB_y, G_SI_x, G_SI_y, G_SOD_x, G_SOD_y, G_WB_x, G_WB_y, G_WI_x, G_WI_y, G_WOD_x, G_WOD_y = G_load_m(4800)

    for i in range(exper_epoch):

        print(i+1, "_번째 BAGAN 현재 실험 진행중입니다 ==============================================================")

        # 각 major,minor train,test 비율, 시간(초)
        Train_x,Train_y,Test_x,Test_y = Cnn.One_all_data_split(Major_x,Major_y,S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y,7,7,1) #50,1

        # g로 생성된 넘파이 파일 로드

        #augmentation
        Sum_Train_x = np.concatenate((Train_x, G_SB_x,G_SI_x,G_SOD_x,G_WB_x,G_WI_x,G_WOD_x))
        Sum_Train_y = np.concatenate((Train_y, G_SB_y,G_SI_y,G_SOD_y,G_WB_y,G_WI_y,G_WOD_y))

        #data_loader
        trainset,testset,train_loader,test_loader = Cnn.OneD_Data_loader(Sum_Train_x,Sum_Train_y,Test_x,Test_y,64,32,1)

        'Action ----------------------------------------------------------------------------------------------------------------'
        # CNN 구조 불러오기
        cnn = Cnn.OneD_CNN_first().to(device)

        # Train ~ eval 까지 한번에
        confusion,precision, recall, f1 = Cnn.train_eval(train_loader, test_loader,cnn,1e-4,40)

        perform = [precision, recall, f1]

        Experiment_Result.append(perform)
        Confusion_Result.append(confusion)

        # 'Save perform ----------------------------------------------------------------------------------------------------------'
        # #confusion_matrix 저장
        # df = pd.DataFrame(confusion)
        # df.to_csv('C:/Users/com/Desktop/pytorch/save_performance/confusion/confusion5.csv',index=False,header =False)
        #
        #
        # with open("C:/Users/com/Desktop/pytorch/save_performance/precision_recall_f1/action5.csv", 'w') as file:
        #     writer = csv.writer(file)
        #     writer.writerow(perform)

        # total_test_time = time.time() - total_start_time
        # print('총 실험 소요된 시간 ... : {:.2f}'.format(total_test_time))

    # presicison, recall, f1 저장
    Experiment_Result = np.array(Experiment_Result)
    df_1 = pd.DataFrame(Experiment_Result)
    df_1.to_csv('C:/Users/com/Desktop/pytorch/save_performance/bagan/precision_recall_f1/BAGAN_perform(M).csv', index=False, header=False)

    # confusion matrix 저장
    Confusion_Result = np.array(Confusion_Result)
    Confusion_Result = Confusion_Result.reshape((-1, 7))
    df_2 = pd.DataFrame(Confusion_Result)
    df_2.to_csv('C:/Users/com/Desktop/pytorch/save_performance/bagan/confusion/BAGAN_confusion_matrix(M).csv', index=False, header=False)

    return Experiment_Result,Confusion_Result
def BAGAN_experiment_W(Major_x,Major_y,S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y,device,exper_epoch):
    # total_start_time = time.time()

    Experiment_Result = []
    Confusion_Result = []

    'Generated data load ---------------------------------------------------------------------------------------------------------'

    G_SB_x, G_SB_y, G_SI_x, G_SI_y, G_SOD_x, G_SOD_y, G_WB_x, G_WB_y, G_WI_x, G_WI_y, G_WOD_x, G_WOD_y = G_load_w(4800)

    for i in range(exper_epoch):

        print(i+1, "_번째 BAGAN 현재 실험 진행중입니다 ==============================================================")

        # 각 major,minor train,test 비율, 시간(초)
        Train_x,Train_y,Test_x,Test_y = Cnn.One_all_data_split(Major_x,Major_y,S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y,7,7,1) #50,1

        # g로 생성된 넘파이 파일 로드

        #augmentation
        Sum_Train_x = np.concatenate((Train_x, G_SB_x,G_SI_x,G_SOD_x,G_WB_x,G_WI_x,G_WOD_x))
        Sum_Train_y = np.concatenate((Train_y, G_SB_y,G_SI_y,G_SOD_y,G_WB_y,G_WI_y,G_WOD_y))

        #data_loader
        trainset,testset,train_loader,test_loader = Cnn.OneD_Data_loader(Sum_Train_x,Sum_Train_y,Test_x,Test_y,64,32,1)

        'Action ----------------------------------------------------------------------------------------------------------------'
        # CNN 구조 불러오기
        cnn = Cnn.OneD_CNN_first().to(device)

        # Train ~ eval 까지 한번에
        confusion,precision, recall, f1 = Cnn.train_eval(train_loader, test_loader,cnn,1e-4,40)

        perform = [precision, recall, f1]

        Experiment_Result.append(perform)
        Confusion_Result.append(confusion)

        # 'Save perform ----------------------------------------------------------------------------------------------------------'
        # #confusion_matrix 저장
        # df = pd.DataFrame(confusion)
        # df.to_csv('C:/Users/com/Desktop/pytorch/save_performance/confusion/confusion5.csv',index=False,header =False)
        #
        #
        # with open("C:/Users/com/Desktop/pytorch/save_performance/precision_recall_f1/action5.csv", 'w') as file:
        #     writer = csv.writer(file)
        #     writer.writerow(perform)

        # total_test_time = time.time() - total_start_time
        # print('총 실험 소요된 시간 ... : {:.2f}'.format(total_test_time))

    # presicison, recall, f1 저장
    Experiment_Result = np.array(Experiment_Result)
    df_1 = pd.DataFrame(Experiment_Result)
    df_1.to_csv('C:/Users/com/Desktop/pytorch/save_performance/bagan/precision_recall_f1/BAGAN_perform(W).csv', index=False, header=False)

    # confusion matrix 저장
    Confusion_Result = np.array(Confusion_Result)
    Confusion_Result = Confusion_Result.reshape((-1, 7))
    df_2 = pd.DataFrame(Confusion_Result)
    df_2.to_csv('C:/Users/com/Desktop/pytorch/save_performance/bagan/confusion/BAGAN_confusion_matrix(W).csv', index=False, header=False)

    return Experiment_Result,Confusion_Result


# Experiment_Result,Confusion_Result = BAGAN_experiment(Major_x,Major_y,S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y,device,5)
#
# print()
# #
# #
























