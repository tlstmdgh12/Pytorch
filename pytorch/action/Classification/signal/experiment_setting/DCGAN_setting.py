import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset,DataLoader,random_split
import model.structure.CNN as Cnn
import load as Data_load
import load.Data_load as load
import pandas as pd
import numpy as np
import time
from matplotlib import pyplot as plt
from sklearn.metrics import accuracy_score, f1_score,precision_score, recall_score, confusion_matrix
torch.cuda.empty_cache() #gpu 캐시 데이터 삭제 - gpu out-of-memory 해결
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

'data load -------------------------------------------------------------------------------------------------------------'
# total_start_time = time.time()
#
# #major 로드 / 10240 - 총 4800개
# Major_x,Major_y=load.ONE_sample_Read('D:/Data/signal_data/array/normalization/10240')
#
# Major_x = Major_x[:4800]
# Major_y = Major_y[:4800]
#
# # minor 로드 / sample 갯수 10240 - (4850/3000), 5120 - (9700/6000), 2560 -(19400/12000)
# S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y=load.ONE_mi_sample_Read('D:/Data/signal_data/csv/normalization/10240',1,48,48*2,10240,42) #97,3

def Dcgan_experiment_S(Major_x,Major_y,S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y,device,exper_epoch):
    # total_start_time = time.time()

    Perform_Result = []
    Confusion_Result = []

    'Generated data load ---------------------------------------------------------------------------------------------------------'
    encoder = Deep.Encoder4().to(device)
    decoder = Deep.Decoder4().to(device)

    # trainset,testset,train_loader,test_loader = Cnn.OneD_Data_loader(Train_x,Train_y,Test_x,Test_y,16,32,1)
    trainset, train_loader = Cnn.OneD_Data_trainloader(Train_x, Train_y, 32, 1)

    # epochs,batch_size,train_x,train_y,train_loader - deepsmote train과 모델 save할때만 씀
    x, x_hat, x_sample_new, x_sample_hat = Deep.Train_save(encoder, decoder, 0.0005, 90, 32, Train_x, Train_y,train_loader, 0.8)

    for i in range(exper_epoch):

        print(i + 1, "번째 DCGAN 현재 실험 진행중입니다 ==============================================================")

        # 각 major,minor train,test 비율, 시간(초)
        Train_x,Train_y,Test_x,Test_y = Cnn.One_all_data_split(Major_x,Major_y,S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y,7,7,1) #50,1

        # g로 생성된 csv 파일 불러오기
        # G_x,G_y= load.G_ONE_Imbal_class_Read('C:/Users/com/Desktop/pytorch/GAN/generative_csv/10240/DCGAN',10)

        #augmentation
        Sum_Train_x = np.concatenate((Train_x, G_x))
        Sum_Train_y = np.concatenate((Train_y, G_y))

        #data_loader
        trainset,testset,train_loader,test_loader = Cnn.OneD_Data_loader(Sum_Train_x,Sum_Train_y,Test_x,Test_y,64,32,1)

        'action-------------------------------------------------------------------------------------------------------------'
        # CNN 구조 불러오기
        cnn = Cnn.OneD_CNN_first().to(device)

        # Train ~ eval 까지 한번에
        confusion, precision, recall, f1 = Cnn.train_eval(train_loader, test_loader, cnn, 1e-4, 40)

        perform = [precision, recall, f1]

        Perform_Result.append(perform)
        Confusion_Result.append(confusion)

    # presicison, recall, f1 저장
    Perform_Result = np.array(Perform_Result)
    df_1 = pd.DataFrame(Perform_Result)
    df_1.to_csv('C:/Users/com/Desktop/pytorch/save_performance/dcgan/precision_recall_f1/DCGAN_perform(S).csv', index=False,header=False)

    # confusion matrix 저장
    Confusion_Result = np.array(Confusion_Result)
    Confusion_Result = Confusion_Result.reshape((-1, 7))
    df_2 = pd.DataFrame(Confusion_Result)
    df_2.to_csv('C:/Users/com/Desktop/pytorch/save_performance/dcgan/confusion/DCGAN_confusion_matrix(S).csv', index=False,header=False)

    # total_test_time = time.time() - total_start_time
    # print('총 실험 소요된 시간 ... : {:.2f}'.format(total_test_time))

    return Perform_Result, Confusion_Result

def Dcgan_experiment_M(Major_x,Major_y,S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y,device,exper_epoch):
    # total_start_time = time.time()

    Perform_Result = []
    Confusion_Result = []

    'Generated data load ---------------------------------------------------------------------------------------------------------'

    # g로 생성된 넘파이 파일 로드
    G_x = np.load('D:/Data/signal_data/array/generated/medium_imbalance/dcgan/G_x.npy')
    G_y = np.load('D:/Data/signal_data/array/generated/medium_imbalance/dcgan/G_y.npy')

    for i in range(exper_epoch):

        print(i + 1, "번째 DCGAN 현재 실험 진행중입니다 ==============================================================")

        # 각 major,minor train,test 비율, 시간(초)
        Train_x,Train_y,Test_x,Test_y = Cnn.One_all_data_split(Major_x,Major_y,S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y,7,7,1) #50,1

        #g로 생성된 csv 파일 불러오기
        # G_x,G_y= load.G_ONE_Imbal_class_Read('C:/Users/com/Desktop/pytorch/GAN/generative_csv/10240/DCGAN',10)

        #augmentation
        Sum_Train_x = np.concatenate((Train_x, G_x))
        Sum_Train_y = np.concatenate((Train_y, G_y))

        #data_loader
        trainset,testset,train_loader,test_loader = Cnn.OneD_Data_loader(Sum_Train_x,Sum_Train_y,Test_x,Test_y,64,32,1)

        'action-------------------------------------------------------------------------------------------------------------'
        # CNN 구조 불러오기
        cnn = Cnn.OneD_CNN_first().to(device)

        # Train ~ eval 까지 한번에
        confusion, precision, recall, f1 = Cnn.train_eval(train_loader, test_loader, cnn, 1e-4, 40)

        perform = [precision, recall, f1]

        Perform_Result.append(perform)
        Confusion_Result.append(confusion)

    # presicison, recall, f1 저장
    Perform_Result = np.array(Perform_Result)
    df_1 = pd.DataFrame(Perform_Result)
    df_1.to_csv('C:/Users/com/Desktop/pytorch/save_performance/dcgan/precision_recall_f1/DCGAN_perform(M).csv', index=False,header=False)

    # confusion matrix 저장
    Confusion_Result = np.array(Confusion_Result)
    Confusion_Result = Confusion_Result.reshape((-1, 7))
    df_2 = pd.DataFrame(Confusion_Result)
    df_2.to_csv('C:/Users/com/Desktop/pytorch/save_performance/dcgan/confusion/DCGAN_confusion_matrix(M).csv', index=False,header=False)

    # total_test_time = time.time() - total_start_time
    # print('총 실험 소요된 시간 ... : {:.2f}'.format(total_test_time))

    return Perform_Result, Confusion_Result

def Dcgan_experiment_W(Major_x,Major_y,S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y,device,exper_epoch):
    # total_start_time = time.time()

    Perform_Result = []
    Confusion_Result = []


    'Generated data load ---------------------------------------------------------------------------------------------------------'

    # g로 생성된 넘파이 파일 로드
    G_x = np.load('D:/Data/signal_data/array/generated/weak_imbalance/dcgan/G_x.npy')
    G_y = np.load('D:/Data/signal_data/array/generated/weak_imbalance/dcgan/G_y.npy')

    for i in range(exper_epoch):

        print(i + 1, "번째 DCGAN 현재 실험 진행중입니다 ==============================================================")

        # 각 major,minor train,test 비율, 시간(초)
        Train_x,Train_y,Test_x,Test_y = Cnn.One_all_data_split(Major_x,Major_y,S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y,7,7,1) #50,1

        #g로 생성된 csv 파일 불러오기
        # G_x,G_y= load.G_ONE_Imbal_class_Read('C:/Users/com/Desktop/pytorch/GAN/generative_csv/10240/DCGAN',10)

        #augmentation
        Sum_Train_x = np.concatenate((Train_x, G_x))
        Sum_Train_y = np.concatenate((Train_y, G_y))

        #data_loader
        trainset,testset,train_loader,test_loader = Cnn.OneD_Data_loader(Sum_Train_x,Sum_Train_y,Test_x,Test_y,64,32,1)

        'action-------------------------------------------------------------------------------------------------------------'
        # CNN 구조 불러오기
        cnn = Cnn.OneD_CNN_first().to(device)

        # Train ~ eval 까지 한번에
        confusion, precision, recall, f1 = Cnn.train_eval(train_loader, test_loader, cnn, 1e-4, 40)

        perform = [precision, recall, f1]

        Perform_Result.append(perform)
        Confusion_Result.append(confusion)

    # presicison, recall, f1 저장
    Perform_Result = np.array(Perform_Result)
    df_1 = pd.DataFrame(Perform_Result)
    df_1.to_csv('C:/Users/com/Desktop/pytorch/save_performance/dcgan/precision_recall_f1/DCGAN_perform(W).csv', index=False,header=False)

    # confusion matrix 저장
    Confusion_Result = np.array(Confusion_Result)
    Confusion_Result = Confusion_Result.reshape((-1, 7))
    df_2 = pd.DataFrame(Confusion_Result)
    df_2.to_csv('C:/Users/com/Desktop/pytorch/save_performance/dcgan/confusion/DCGAN_confusion_matrix(W).csv', index=False,header=False)

    # total_test_time = time.time() - total_start_time
    # print('총 실험 소요된 시간 ... : {:.2f}'.format(total_test_time))

    return Perform_Result, Confusion_Result

# Perform_Result,Confusion_Result = Dcgan_experiment(Major_x,Major_y,S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y, device,20)








