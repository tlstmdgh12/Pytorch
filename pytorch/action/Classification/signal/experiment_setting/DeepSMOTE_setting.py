import model.structure.CNN as Cnn
import model.structure.DeepSMOTE as Deep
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


# 기존 shuffled recon loss
def DeepSMOTE_experiment_S(Major_x,Major_y,S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y,device,exper_epoch,k):
    total_start_time = time.time()

    Perform_Result = []
    Confusion_Result = []

    encoder = Deep.Encoder3().to(device)
    decoder = Deep.Decoder3().to(device)

    for i in range(exper_epoch):
        print(i + 1, " 번째 S_ DeepSMOTE 현재 실험 진행중입니다 ==============================================================")

        '#1 Deepsmote Train ---------------------------------------------------------------------------------------------'

        # Mj shuffle
        np.random.shuffle(Major_x)

        Train_x, Train_y, Test_x, Test_y = Cnn.One_all_data_split(Major_x, Major_y, S_Minor_x, S_Minor_y, W_Minor_x, W_Minor_y, 7, 7, 1)

        train_loader = Cnn.OneD_Data_trainloader(Train_x, Train_y, 32, 1)

        # epochs,batch_size,train_x,train_y,train_loader - deepsmote train과 모델 save할때만 씀
        Deep.Train_save(encoder, decoder, 0.0005, 11, 32, Train_x, Train_y, train_loader)

        # latent = Deep.Train_plot_save(encoder, decoder, 0.0005, 51, 32, Train_x, Train_y, train_loader, 0.8)

        '#2 Augmentation(by deepsmote) ----------------------------------------------------------------------------------'

        # 클래스 별로 전체 train data를 한번에 input으로 하여 데이터 generate 진행
        enc_model = 'bal_enc.pth'
        dec_model = 'bal_dec.pth'

        G_x1, G_y1 = Deep.Agumentation(encoder, decoder, Train_x, Train_y, enc_model, dec_model, 900,k)
        G_x2, G_y2 = Deep.Agumentation(encoder, decoder, Train_x, Train_y, enc_model, dec_model, 800,k)
        G_x3, G_y3 = Deep.Agumentation(encoder, decoder, Train_x, Train_y, enc_model, dec_model, 800,k)
        G_x4, G_y4 = Deep.Agumentation(encoder, decoder, Train_x, Train_y, enc_model, dec_model, 800,k)

        G_x = np.concatenate((G_x1, G_x2, G_x3, G_x4))
        G_y = np.concatenate((G_y1, G_y2, G_y3, G_y4))

        # augmentation
        Sum_Train_x = np.concatenate((Train_x, G_x))
        Sum_Train_y = np.concatenate((Train_y, G_y))


        '#3 Classification perform check -------------------------------------------------------------------------------'

        # Classification용 Data loader
        train_loader, test_loader = Cnn.OneD_Data_loader(Sum_Train_x, Sum_Train_y, Test_x, Test_y, 64, 32, 1)

        # CNN 구조 불러오기
        cnn = Cnn.OneD_CNN_first().to(device)

        # CNN Train ~ eval 까지 한번에
        confusion, precision, recall, f1 = Cnn.train_eval(train_loader, test_loader, cnn, 1e-4, 10)

        perform = [precision, recall, f1]

        Perform_Result.append(perform)
        Confusion_Result.append(confusion)

    # Presicison, recall, f1 저장
    Perform_Result = np.array(Perform_Result)
    df_1 = pd.DataFrame(Perform_Result)
    df_1.to_csv('C:/Users/com/Desktop/pytorch/save_performance/DeepSMOTE/precision_recall_f1/Deep_perform(S).csv',
                index=False, header=False)

    # confusion matrix 저장
    Confusion_Result = np.array(Confusion_Result)
    Confusion_Result = Confusion_Result.reshape((-1, 7))
    df_2 = pd.DataFrame(Confusion_Result)
    df_2.to_csv('C:/Users/com/Desktop/pytorch/save_performance/DeepSMOTE/confusion/Deep_confusion(S).csv',
                index=False, header=False)

    total_test_time = time.time() - total_start_time
    print('총 실험 소요된 시간 ... : {:.2f}'.format(total_test_time))

    return Perform_Result, Confusion_Result

def DeepSMOTE_experiment_M(Major_x,Major_y,S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y,device,exper_epoch,k):
    total_start_time = time.time()

    Perform_Result = []
    Confusion_Result = []

    encoder = Deep.Encoder3().to(device)
    decoder = Deep.Decoder3().to(device)

    for i in range(exper_epoch):
        print(i + 1, " 번째 M_ DeepSMOTE 현재 실험 진행중입니다 ==============================================================")

        '#1 Deepsmote Train ---------------------------------------------------------------------------------------------'
        # mj shuffle
        np.random.shuffle(Major_x)

        Train_x, Train_y, Test_x, Test_y = Cnn.One_all_data_split(Major_x, Major_y, S_Minor_x, S_Minor_y, W_Minor_x, W_Minor_y, 7, 7, 1)

        train_loader = Cnn.OneD_Data_trainloader(Train_x, Train_y, 32, 1)

        # epochs,batch_size,train_x,train_y,train_loader - deepsmote train과 모델 save할때만 씀
        Deep.Train_save(encoder, decoder, 0.0001, 191, 32, Train_x, Train_y, train_loader)

        # latent = Deep.Train_plot_save(encoder, decoder, 0.0005, 51, 32, Train_x, Train_y, train_loader, 0.8)

        '#2 Augmentation(by deepsmote) ----------------------------------------------------------------------------------'

        # 클래스 별로 전체 train data를 한번에 input으로 하여 데이터 generate 진행
        enc_model = 'bal_enc.pth'
        dec_model = 'bal_dec.pth'

        G_x1, G_y1 = Deep.Agumentation(encoder, decoder, Train_x, Train_y, enc_model, dec_model, 900,k)
        G_x2, G_y2 = Deep.Agumentation(encoder, decoder, Train_x, Train_y, enc_model, dec_model, 800,k)
        G_x3, G_y3 = Deep.Agumentation(encoder, decoder, Train_x, Train_y, enc_model, dec_model, 800,k)
        G_x4, G_y4 = Deep.Agumentation(encoder, decoder, Train_x, Train_y, enc_model, dec_model, 800,k)

        G_x = np.concatenate((G_x1, G_x2, G_x3, G_x4))
        G_y = np.concatenate((G_y1, G_y2, G_y3, G_y4))

        # augmentation
        Sum_Train_x = np.concatenate((Train_x, G_x))
        Sum_Train_y = np.concatenate((Train_y, G_y))

        '#3 Classification perform check -------------------------------------------------------------------------------'

        # Classification용 Data loader
        train_loader, test_loader = Cnn.OneD_Data_loader(Sum_Train_x, Sum_Train_y, Test_x, Test_y, 64, 32, 1)

        # CNN 구조 불러오기
        cnn = Cnn.OneD_CNN_first().to(device)

        # CNN Train ~ eval 까지 한번에
        confusion, precision, recall, f1 = Cnn.train_eval(train_loader, test_loader, cnn, 1e-4, 10)

        perform = [precision, recall, f1]

        Perform_Result.append(perform)
        Confusion_Result.append(confusion)

    # Presicison, recall, f1 저장
    Perform_Result = np.array(Perform_Result)
    df_1 = pd.DataFrame(Perform_Result)
    df_1.to_csv('C:/Users/com/Desktop/pytorch/save_performance/DeepSMOTE/precision_recall_f1/Deep_perform(M).csv',
                index=False, header=False)

    # confusion matrix 저장
    Confusion_Result = np.array(Confusion_Result)
    Confusion_Result = Confusion_Result.reshape((-1, 7))
    df_2 = pd.DataFrame(Confusion_Result)
    df_2.to_csv('C:/Users/com/Desktop/pytorch/save_performance/DeepSMOTE/confusion/Deep_confusion(M).csv',
                index=False, header=False)

    total_test_time = time.time() - total_start_time
    print('총 실험 소요된 시간 ... : {:.2f}'.format(total_test_time))

    return Perform_Result, Confusion_Result

def DeepSMOTE_experiment_W(Major_x,Major_y,S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y,device,exper_epoch,k):
    total_start_time = time.time()

    Perform_Result = []
    Confusion_Result = []

    encoder = Deep.Encoder3().to(device)
    decoder = Deep.Decoder3().to(device)

    for i in range(exper_epoch):
        print(i + 1, " 번째 W_ DeepSMOTE 현재 실험 진행중입니다 ==============================================================")

        '#1 Deepsmote Train ---------------------------------------------------------------------------------------------'
        # mj shuffle
        np.random.shuffle(Major_x)

        Train_x, Train_y, Test_x, Test_y = Cnn.One_all_data_split(Major_x, Major_y, S_Minor_x, S_Minor_y, W_Minor_x, W_Minor_y, 7, 7, 1)

        train_loader = Cnn.OneD_Data_trainloader(Train_x, Train_y, 32, 1)

        # epochs,batch_size,train_x,train_y,train_loader - deepsmote train과 모델 save할때만 씀
        Deep.Train_save(encoder, decoder, 0.0005, 11, 32, Train_x, Train_y, train_loader)

        # latent = Deep.Train_plot_save(encoder, decoder, 0.0005, 51, 32, Train_x, Train_y, train_loader, 0.8)

        '#2 Augmentation(by deepsmote) ----------------------------------------------------------------------------------'

        # 클래스 별로 전체 train data를 한번에 input으로 하여 데이터 generate 진행
        enc_model = 'bal_enc.pth'
        dec_model = 'bal_dec.pth'

        G_x1, G_y1 = Deep.Agumentation(encoder, decoder, Train_x, Train_y, enc_model, dec_model, 900,k)
        G_x2, G_y2 = Deep.Agumentation(encoder, decoder, Train_x, Train_y, enc_model, dec_model, 800,k)
        G_x3, G_y3 = Deep.Agumentation(encoder, decoder, Train_x, Train_y, enc_model, dec_model, 800,k)
        G_x4, G_y4 = Deep.Agumentation(encoder, decoder, Train_x, Train_y, enc_model, dec_model, 800,k)

        G_x = np.concatenate((G_x1, G_x2, G_x3, G_x4))
        G_y = np.concatenate((G_y1, G_y2, G_y3, G_y4))

        # augmentation
        Sum_Train_x = np.concatenate((Train_x, G_x))
        Sum_Train_y = np.concatenate((Train_y, G_y))


        '#3 Classification perform check -------------------------------------------------------------------------------'

        # Classification용 Data loader
        train_loader, test_loader = Cnn.OneD_Data_loader(Sum_Train_x, Sum_Train_y, Test_x, Test_y, 64, 32, 1)

        # CNN 구조 불러오기
        cnn = Cnn.OneD_CNN_first().to(device)

        # CNN Train ~ eval 까지 한번에
        confusion, precision, recall, f1 = Cnn.train_eval(train_loader, test_loader, cnn, 1e-4, 20)

        perform = [precision, recall, f1]

        Perform_Result.append(perform)
        Confusion_Result.append(confusion)

    # Presicison, recall, f1 저장
    Perform_Result = np.array(Perform_Result)
    df_1 = pd.DataFrame(Perform_Result)
    df_1.to_csv('C:/Users/com/Desktop/pytorch/save_performance/DeepSMOTE/precision_recall_f1/Deep_perform(W).csv',
                index=False, header=False)

    # confusion matrix 저장
    Confusion_Result = np.array(Confusion_Result)
    Confusion_Result = Confusion_Result.reshape((-1, 7))
    df_2 = pd.DataFrame(Confusion_Result)
    df_2.to_csv('C:/Users/com/Desktop/pytorch/save_performance/DeepSMOTE/confusion/Deep_confusion(W).csv',
                index=False, header=False)

    total_test_time = time.time() - total_start_time
    print('총 실험 소요된 시간 ... : {:.2f}'.format(total_test_time))

    return Perform_Result, Confusion_Result

# 기존 Batchnorm 있는 버전
def Batch_DeepSMOTE_experiment_S(Major_x,Major_y,S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y,device,exper_epoch,k):
    total_start_time = time.time()

    Perform_Result = []
    Confusion_Result = []

    encoder = Deep.Encoder5().to(device)
    decoder = Deep.Decoder5().to(device)

    for i in range(exper_epoch):
        print(i + 1, " 번째 Batch_S_ DeepSMOTE 현재 실험 진행중입니다 ==============================================================")

        '#1 Deepsmote Train ----------------------------------------------------------------------------------------------------'
        # mj shuffle
        np.random.shuffle(Major_x)

        Train_x, Train_y, Test_x, Test_y = Cnn.One_all_data_split(Major_x, Major_y, S_Minor_x, S_Minor_y, W_Minor_x, W_Minor_y, 7, 7, 1)

        # trainset,testset,train_loader,test_loader = Cnn.OneD_Data_loader(Train_x,Train_y,Test_x,Test_y,16,32,1)
        trainset, train_loader = Cnn.OneD_Data_trainloader(Train_x, Train_y, 32, 1)

        # epochs,batch_size,train_x,train_y,train_loader - deepsmote train과 모델 save할때만 씀
        # x, x_hat, x_sample_new, x_sample_hat = Deep.NOT_shuffle_train_save(encoder, decoder, 0.0005, 2, 32, Train_x, Train_y,train_loader, 0.8)
        Deep.Train_save(encoder, decoder, 0.0005,191, 32, Train_x,Train_y, train_loader, 0.8)

        # latent = Deep.Train_plot_save(encoder, decoder, 0.0005, 51, 32, Train_x, Train_y, train_loader, 0.8)

        '#2 Augmentation(by deepsmote) ---------------------------------------------------------------------------------'

        # 클래스 별로 전체 train data를 한번에 input으로 하여 데이터 generate 진행
        G_x1, G_y1 = Deep.Agumentation(encoder, decoder, Train_x, Train_y, 'enc_190.pth', 'dec_190.pth', 900,k)
        G_x2, G_y2 = Deep.Agumentation(encoder, decoder, Train_x, Train_y, 'enc_190.pth', 'dec_190.pth', 800,k)
        G_x3, G_y3 = Deep.Agumentation(encoder, decoder, Train_x, Train_y, 'enc_190.pth', 'dec_190.pth', 800,k)
        G_x4, G_y4 = Deep.Agumentation(encoder, decoder, Train_x, Train_y, 'enc_190.pth', 'dec_190.pth', 800,k)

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
    df_1.to_csv('C:/Users/com/Desktop/pytorch/save_performance/DeepSMOTE/precision_recall_f1/Deep_perform(S)_batchnorm.csv',
                index=False, header=False)

    # confusion matrix 저장
    Confusion_Result = np.array(Confusion_Result)
    Confusion_Result = Confusion_Result.reshape((-1, 7))
    df_2 = pd.DataFrame(Confusion_Result)
    df_2.to_csv('C:/Users/com/Desktop/pytorch/save_performance/DeepSMOTE/confusion/Deep_confusion(S)_batchnorm.csv',
                index=False, header=False)

    total_test_time = time.time() - total_start_time
    print('총 실험 소요된 시간 ... : {:.2f}'.format(total_test_time))

    return Perform_Result, Confusion_Result

def Batch_DeepSMOTE_experiment_M(Major_x,Major_y,S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y,device,exper_epoch,k):
    total_start_time = time.time()

    Perform_Result = []
    Confusion_Result = []

    encoder = Deep.Encoder5().to(device)
    decoder = Deep.Decoder5().to(device)

    for i in range(exper_epoch):
        print(i + 1, " 번째 Batch_M_ DeepSMOTE 현재 실험 진행중입니다 ==============================================================")

        '# Data setting----------------------------------------------------------------------------------------------------'
        # mj shuffle
        np.random.shuffle(Major_x)

        Train_x, Train_y, Test_x, Test_y = Cnn.One_all_data_split(Major_x, Major_y, S_Minor_x, S_Minor_y, W_Minor_x, W_Minor_y, 7, 7, 1)

        # trainset,testset,train_loader,test_loader = Cnn.OneD_Data_loader(Train_x,Train_y,Test_x,Test_y,16,32,1)
        trainset, train_loader = Cnn.OneD_Data_trainloader(Train_x, Train_y, 32, 1)

        # epochs,batch_size,train_x,train_y,train_loader - deepsmote train과 모델 save할때만 씀
        Deep.Train_save(encoder, decoder, 0.0005, 191, 32, Train_x, Train_y, train_loader, 0.8)

        '# Augmentation(by deepsmote)-------------------------------------------------------------------------------------------'

        # 클래스 별로 전체 train data를 한번에 input으로 하여 데이터 generate 진행 -> gpu 부족으로 데이터를 조금씩 나눠서 generate 진행
        G_x1, G_y1 = Deep.Agumentation(encoder, decoder, Train_x, Train_y, 'enc_190.pth', 'dec_190.pth', 900,k)
        G_x2, G_y2 = Deep.Agumentation(encoder, decoder, Train_x, Train_y, 'enc_190.pth', 'dec_190.pth', 800,k)
        G_x3, G_y3 = Deep.Agumentation(encoder, decoder, Train_x, Train_y, 'enc_190.pth', 'dec_190.pth', 800,k)
        G_x4, G_y4 = Deep.Agumentation(encoder, decoder, Train_x, Train_y, 'enc_190.pth', 'dec_190.pth', 800,k)

        G_x = np.concatenate((G_x1, G_x2, G_x3, G_x4))
        G_y = np.concatenate((G_y1, G_y2, G_y3, G_y4))

        # augmentation
        Sum_Train_x = np.concatenate((Train_x, G_x))
        Sum_Train_y = np.concatenate((Train_y, G_y))

        # Data loader
        train_loader, test_loader = Cnn.OneD_Data_loader(Sum_Train_x, Sum_Train_y, Test_x, Test_y,64, 32, 1)

        'action-------------------------------------------------------------------------------------------------------------'
        # CNN 구조 불러오기
        cnn = Cnn.OneD_CNN_first().to(device)

        # Train ~ eval 까지 한번에
        confusion, precision, recall, f1 = Cnn.train_eval(train_loader, test_loader, cnn, 1e-4, 30)

        perform = [precision, recall, f1]

        Perform_Result.append(perform)
        Confusion_Result.append(confusion)

    # presicison, recall, f1 저장
    Perform_Result = np.array(Perform_Result)
    df_1 = pd.DataFrame(Perform_Result)
    df_1.to_csv('C:/Users/com/Desktop/pytorch/save_performance/DeepSMOTE/precision_recall_f1/Deep_perform(M)_batchnorm.csv',
                index=False, header=False)

    # confusion matrix 저장
    Confusion_Result = np.array(Confusion_Result)
    Confusion_Result = Confusion_Result.reshape((-1, 7))
    df_2 = pd.DataFrame(Confusion_Result)
    df_2.to_csv('C:/Users/com/Desktop/pytorch/save_performance/DeepSMOTE/confusion/Deep_confusion_matrix(M)_batchnorm.csv',
                index=False, header=False)

    total_test_time = time.time() - total_start_time
    print('총 실험 소요된 시간 ... : {:.2f}'.format(total_test_time))

    return Perform_Result, Confusion_Result

def Batch_DeepSMOTE_experiment_W(Major_x,Major_y,S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y,device,exper_epoch,k):
    total_start_time = time.time()

    Perform_Result = []
    Confusion_Result = []

    encoder = Deep.Encoder3().to(device)
    decoder = Deep.Decoder3().to(device)

    for i in range(exper_epoch):
        print(i + 1, " 번째 Batch_W_ DeepSMOTE 현재 실험 진행중입니다 ==============================================================")

        '# Data setting----------------------------------------------------------------------------------------------------'
        # mj shuffle
        np.random.shuffle(Major_x)

        Train_x, Train_y, Test_x, Test_y = Cnn.One_all_data_split(Major_x, Major_y, S_Minor_x, S_Minor_y, W_Minor_x, W_Minor_y, 7, 7, 1)

        # trainset,testset,train_loader,test_loader = Cnn.OneD_Data_loader(Train_x,Train_y,Test_x,Test_y,16,32,1)
        trainset, train_loader = Cnn.OneD_Data_trainloader(Train_x, Train_y, 32, 1)

        # epochs,batch_size,train_x,train_y,train_loader - deepsmote train과 모델 save할때만 씀
        Deep.Train_save(encoder, decoder, 0.0005, 191, 32, Train_x, Train_y,train_loader, 0.8)

        '# Augmentation(by deepsmote)-------------------------------------------------------------------------------------------'

        # 클래스 별로 전체 train data를 한번에 input으로 하여 데이터 generate 진행
        G_x1, G_y1 = Deep.Agumentation(encoder, decoder, Train_x, Train_y, 'enc_190.pth', 'dec_190.pth', 900,k)
        G_x2, G_y2 = Deep.Agumentation(encoder, decoder, Train_x, Train_y, 'enc_190.pth', 'dec_190.pth', 800,k)
        G_x3, G_y3 = Deep.Agumentation(encoder, decoder, Train_x, Train_y, 'enc_190.pth', 'dec_190.pth', 800,k)
        G_x4, G_y4 = Deep.Agumentation(encoder, decoder, Train_x, Train_y, 'enc_190.pth', 'dec_190.pth', 800,k)

        G_x = np.concatenate((G_x1, G_x2, G_x3, G_x4))
        G_y = np.concatenate((G_y1, G_y2, G_y3, G_y4))

        #augmentation
        Sum_Train_x = np.concatenate((Train_x, G_x))
        Sum_Train_y = np.concatenate((Train_y, G_y))

        #Data loader
        train_loader, test_loader = Cnn.OneD_Data_loader(Sum_Train_x, Sum_Train_y, Test_x, Test_y,64, 32, 1)

        'action-------------------------------------------------------------------------------------------------------------'
        # CNN 구조 불러오기
        cnn = Cnn.OneD_CNN_first().to(device)

        # Train ~ eval 까지 한번에
        confusion, precision, recall, f1 = Cnn.train_eval(train_loader, test_loader, cnn, 1e-4, 30)

        perform = [precision, recall, f1]

        Perform_Result.append(perform)
        Confusion_Result.append(confusion)

    # presicison, recall, f1 저장
    Perform_Result = np.array(Perform_Result)
    df_1 = pd.DataFrame(Perform_Result)
    df_1.to_csv('C:/Users/com/Desktop/pytorch/save_performance/DeepSMOTE/precision_recall_f1/Deep_perform(W)_batchnorm.csv', index=False,header=False)

    # confusion matrix 저장
    Confusion_Result = np.array(Confusion_Result)
    Confusion_Result = Confusion_Result.reshape((-1, 7))
    df_2 = pd.DataFrame(Confusion_Result)
    df_2.to_csv('C:/Users/com/Desktop/pytorch/save_performance/DeepSMOTE/confusion/Deep_confusion_matrix(W)_batchnorm.csv', index=False,header=False)

    total_test_time = time.time() - total_start_time
    print('총 실험 소요된 시간 ... : {:.2f}'.format(total_test_time))

    return Perform_Result, Confusion_Result


# Shuffled recon loss -> latent에서 순서 섞는거 없애고, 같은 클래스 내에서만 계산하는 기능만 유지
def DeepSMOTE_2_experiment_S(Major_x,Major_y,S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y,device,exper_epoch,k):
    total_start_time = time.time()

    Perform_Result = []
    Confusion_Result = []

    encoder = Deep.Encoder4().to(device)
    decoder = Deep.Decoder4().to(device)

    for i in range(exper_epoch):
        print(i + 1, " 번째 S_ DeepSMOTE 현재 실험 진행중입니다 ==============================================================")

        '# Data setting----------------------------------------------------------------------------------------------------'
        # mj shuffle
        np.random.shuffle(Major_x)

        Train_x, Train_y, Test_x, Test_y = Cnn.One_all_data_split(Major_x, Major_y, S_Minor_x, S_Minor_y, W_Minor_x, W_Minor_y, 7, 7, 1)

        # trainset,testset,train_loader,test_loader = Cnn.OneD_Data_loader(Train_x,Train_y,Test_x,Test_y,16,32,1)
        trainset, train_loader = Cnn.OneD_Data_trainloader(Train_x, Train_y, 32, 1)

        # epochs,batch_size,train_x,train_y,train_loader - deepsmote train과 모델 save할때만 씀
        # x, x_hat, x_sample_new, x_sample_hat = Deep.NOT_shuffle_train_save(encoder, decoder, 0.0005, 2, 32, Train_x, Train_y,train_loader, 0.8)
        Deep.Train_save_3(encoder, decoder, 0.0005, 71, 32, Train_x,Train_y, train_loader, 0.8)

        '# Augmentation(by deepsmote)-------------------------------------------------------------------------------------------'

        # 클래스 별로 전체 train data를 한번에 input으로 하여 데이터 generate 진행
        G_x1, G_y1 = Deep.Agumentation(encoder, decoder, Train_x, Train_y, 'enc_70.pth', 'dec_70.pth', 900,k)
        G_x2, G_y2 = Deep.Agumentation(encoder, decoder, Train_x, Train_y, 'enc_70.pth', 'dec_70.pth', 800,k)
        G_x3, G_y3 = Deep.Agumentation(encoder, decoder, Train_x, Train_y, 'enc_70.pth', 'dec_70.pth', 800,k)
        G_x4, G_y4 = Deep.Agumentation(encoder, decoder, Train_x, Train_y, 'enc_70.pth', 'dec_70.pth', 800,k)

        G_x = np.concatenate((G_x1, G_x2, G_x3, G_x4))
        G_y = np.concatenate((G_y1, G_y2, G_y3, G_y4))

        # augmentation
        Sum_Train_x = np.concatenate((Train_x, G_x))
        Sum_Train_y = np.concatenate((Train_y, G_y))

        # Data loader
        trainset, testset, train_loader, test_loader = Cnn.OneD_Data_loader(Sum_Train_x, Sum_Train_y, Test_x, Test_y,64, 32, 1)

        'action-------------------------------------------------------------------------------------------------------------'
        # CNN 구조 불러오기
        cnn = Cnn.OneD_CNN_first().to(device)

        # Train ~ eval 까지 한번에
        confusion, precision, recall, f1 = Cnn.train_eval(train_loader, test_loader, cnn, 1e-4, 30)

        perform = [precision, recall, f1]

        Perform_Result.append(perform)
        Confusion_Result.append(confusion)

    # presicison, recall, f1 저장
    Perform_Result = np.array(Perform_Result)
    df_1 = pd.DataFrame(Perform_Result)
    df_1.to_csv('C:/Users/com/Desktop/pytorch/save_performance/DeepSMOTE_2/precision_recall_f1/Deep_perform(S)_epoch70.csv',
                index=False, header=False)

    # confusion matrix 저장
    Confusion_Result = np.array(Confusion_Result)
    Confusion_Result = Confusion_Result.reshape((-1, 7))
    df_2 = pd.DataFrame(Confusion_Result)
    df_2.to_csv('C:/Users/com/Desktop/pytorch/save_performance/DeepSMOTE_2/confusion/Deep_confusion(S)_epoch70.csv',
                index=False, header=False)

    total_test_time = time.time() - total_start_time
    print('총 실험 소요된 시간 ... : {:.2f}'.format(total_test_time))

    return Perform_Result, Confusion_Result

def DeepSMOTE_2_experiment_M(Major_x,Major_y,S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y,device,exper_epoch,k):
    total_start_time = time.time()

    Perform_Result = []
    Confusion_Result = []

    encoder = Deep.Encoder4().to(device)
    decoder = Deep.Decoder4().to(device)

    for i in range(exper_epoch):
        print(i + 1, " 번째 M_ DeepSMOTE 현재 실험 진행중입니다 ==============================================================")

        '# Data setting----------------------------------------------------------------------------------------------------'
        # mj shuffle
        np.random.shuffle(Major_x)

        Train_x, Train_y, Test_x, Test_y = Cnn.One_all_data_split(Major_x, Major_y, S_Minor_x, S_Minor_y, W_Minor_x, W_Minor_y, 7, 7, 1)

        # trainset,testset,train_loader,test_loader = Cnn.OneD_Data_loader(Train_x,Train_y,Test_x,Test_y,16,32,1)
        trainset, train_loader = Cnn.OneD_Data_trainloader(Train_x, Train_y, 32, 1)

        # epochs,batch_size,train_x,train_y,train_loader - deepsmote train과 모델 save할때만 씀
        Deep.Train_save_3(encoder, decoder, 0.0005, 71, 32, Train_x, Train_y, train_loader, 0.8)

        '# Augmentation(by deepsmote)-------------------------------------------------------------------------------------------'

        # 클래스 별로 전체 train data를 한번에 input으로 하여 데이터 generate 진행
        G_x1, G_y1 = Deep.Agumentation(encoder, decoder, Train_x, Train_y, 'enc_70.pth', 'dec_70.pth', 900,k)
        G_x2, G_y2 = Deep.Agumentation(encoder, decoder, Train_x, Train_y, 'enc_70.pth', 'dec_70.pth', 800,k)
        G_x3, G_y3 = Deep.Agumentation(encoder, decoder, Train_x, Train_y, 'enc_70.pth', 'dec_70.pth', 800,k)
        G_x4, G_y4 = Deep.Agumentation(encoder, decoder, Train_x, Train_y, 'enc_70.pth', 'dec_70.pth', 800,k)

        G_x = np.concatenate((G_x1, G_x2, G_x3, G_x4))
        G_y = np.concatenate((G_y1, G_y2, G_y3, G_y4))

        # augmentation
        Sum_Train_x = np.concatenate((Train_x, G_x))
        Sum_Train_y = np.concatenate((Train_y, G_y))

        # Data loader
        trainset, testset, train_loader, test_loader = Cnn.OneD_Data_loader(Sum_Train_x, Sum_Train_y, Test_x, Test_y,64, 32, 1)

        'action-------------------------------------------------------------------------------------------------------------'
        # CNN 구조 불러오기
        cnn = Cnn.OneD_CNN_first().to(device)

        # Train ~ eval 까지 한번에
        confusion, precision, recall, f1 = Cnn.train_eval(train_loader, test_loader, cnn, 1e-4, 30)

        perform = [precision, recall, f1]

        Perform_Result.append(perform)
        Confusion_Result.append(confusion)

    # presicison, recall, f1 저장
    Perform_Result = np.array(Perform_Result)
    df_1 = pd.DataFrame(Perform_Result)
    df_1.to_csv('C:/Users/com/Desktop/pytorch/save_performance/DeepSMOTE_2/precision_recall_f1/Deep_perform(M)_epoch70.csv',
                index=False, header=False)

    # confusion matrix 저장
    Confusion_Result = np.array(Confusion_Result)
    Confusion_Result = Confusion_Result.reshape((-1, 7))
    df_2 = pd.DataFrame(Confusion_Result)
    df_2.to_csv('C:/Users/com/Desktop/pytorch/save_performance/DeepSMOTE_2/confusion/Deep_confusion_matrix(M)_epoch70.csv',
                index=False, header=False)

    total_test_time = time.time() - total_start_time
    print('총 실험 소요된 시간 ... : {:.2f}'.format(total_test_time))

    return Perform_Result, Confusion_Result

def DeepSMOTE_2_experiment_W(Major_x,Major_y,S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y,device,exper_epoch,k):
    total_start_time = time.time()

    Perform_Result = []
    Confusion_Result = []

    encoder = Deep.Encoder4().to(device)
    decoder = Deep.Decoder4().to(device)

    for i in range(exper_epoch):
        print(i + 1, " 번째 W_ DeepSMOTE 현재 실험 진행중입니다 ==============================================================")

        '# Data setting----------------------------------------------------------------------------------------------------'
        # mj shuffle
        np.random.shuffle(Major_x)

        Train_x, Train_y, Test_x, Test_y = Cnn.One_all_data_split(Major_x, Major_y, S_Minor_x, S_Minor_y, W_Minor_x, W_Minor_y, 7, 7, 1)

        # trainset,testset,train_loader,test_loader = Cnn.OneD_Data_loader(Train_x,Train_y,Test_x,Test_y,16,32,1)
        trainset, train_loader = Cnn.OneD_Data_trainloader(Train_x, Train_y, 32, 1)

        # epochs,batch_size,train_x,train_y,train_loader - deepsmote train과 모델 save할때만 씀
        Deep.Train_save_3(encoder, decoder, 0.0005, 71, 32, Train_x, Train_y,train_loader, 0.8)

        '# Augmentation(by deepsmote)-------------------------------------------------------------------------------------------'

        # 클래스 별로 전체 train data를 한번에 input으로 하여 데이터 generate 진행
        G_x1, G_y1 = Deep.Agumentation(encoder, decoder, Train_x, Train_y, 'enc_70.pth', 'dec_70.pth', 900,k)
        G_x2, G_y2 = Deep.Agumentation(encoder, decoder, Train_x, Train_y, 'enc_70.pth', 'dec_70.pth', 800,k)
        G_x3, G_y3 = Deep.Agumentation(encoder, decoder, Train_x, Train_y, 'enc_70.pth', 'dec_70.pth', 800,k)
        G_x4, G_y4 = Deep.Agumentation(encoder, decoder, Train_x, Train_y, 'enc_70.pth', 'dec_70.pth', 800,k)

        G_x = np.concatenate((G_x1, G_x2, G_x3, G_x4))
        G_y = np.concatenate((G_y1, G_y2, G_y3, G_y4))

        # Augmentation
        Sum_Train_x = np.concatenate((Train_x, G_x))
        Sum_Train_y = np.concatenate((Train_y, G_y))

        # Data loader
        trainset,testset,train_loader,test_loader = Cnn.OneD_Data_loader(Sum_Train_x,Sum_Train_y,Test_x,Test_y,64,32,1)

        'action-------------------------------------------------------------------------------------------------------------'
        # CNN 구조 불러오기
        cnn = Cnn.OneD_CNN_first().to(device)

        # Train ~ eval 까지 한번에
        confusion, precision, recall, f1 = Cnn.train_eval(train_loader, test_loader, cnn, 1e-4, 30)

        perform = [precision, recall, f1]

        Perform_Result.append(perform)
        Confusion_Result.append(confusion)

    # presicison, recall, f1 저장
    Perform_Result = np.array(Perform_Result)
    df_1 = pd.DataFrame(Perform_Result)
    df_1.to_csv('C:/Users/com/Desktop/pytorch/save_performance/DeepSMOTE_2/precision_recall_f1/Deep_perform(W)_epoch70.csv', index=False,header=False)

    # confusion matrix 저장
    Confusion_Result = np.array(Confusion_Result)
    Confusion_Result = Confusion_Result.reshape((-1, 7))
    df_2 = pd.DataFrame(Confusion_Result)
    df_2.to_csv('C:/Users/com/Desktop/pytorch/save_performance/DeepSMOTE_2/confusion/Deep_confusion_matrix(W)_epoch70.csv', index=False,header=False)

    total_test_time = time.time() - total_start_time
    print('총 실험 소요된 시간 ... : {:.2f}'.format(total_test_time))

    return Perform_Result, Confusion_Result

# Major_x,Major_y=load.ONE_sample_Read('D:/Data/signal_data/array/normalization/10240')

# Major_x = Major_x[:4800]
# Major_y = Major_y[:4800]
#
# # minor 로드 / sample 갯수 10240 - (4850/3000), 5120 - (9700/6000), 2560 -(19400/12000)
# S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y=load.ONE_mi_sample_Read('D:/Data/signal_data/csv/normalization/10240',1,96,96*2,10240,42) #97,3

def Border_DeepSMOTE_experiment_S(Major_x,Major_y,S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y,device,exper_epoch,k):
    total_start_time = time.time()

    Perform_Result = []
    Confusion_Result = []

    encoder = Deep.Encoder4().to(device)
    decoder = Deep.Decoder4().to(device)

    for i in range(exper_epoch):
        print(i + 1, " 번째 S_ DeepSMOTE 현재 실험 진행중입니다 ==============================================================")

        '#1 Deepsmote Train ----------------------------------------------------------------------------------------------------'
        # mj shuffle
        np.random.shuffle(Major_x)

        Train_x, Train_y, Test_x, Test_y = Cnn.One_all_data_split(Major_x, Major_y, S_Minor_x, S_Minor_y, W_Minor_x, W_Minor_y, 7, 7, 1)

        # trainset,testset,train_loader,test_loader = Cnn.OneD_Data_loader(Train_x,Train_y,Test_x,Test_y,16,32,1)
        trainset, train_loader = Cnn.OneD_Data_trainloader(Train_x, Train_y, 32, 1)

        # epochs,batch_size,train_x,train_y,train_loader - deepsmote train과 모델 save할때만 씀
        # x, x_hat, x_sample_new, x_sample_hat = Deep.NOT_shuffle_train_save(encoder, decoder, 0.0005, 2, 32, Train_x, Train_y,train_loader, 0.8)
        Deep.Train_save(encoder, decoder, 0.0005, 191, 32, Train_x,Train_y, train_loader, 0.8)


        '#2 Augmentation(by deepsmote) ---------------------------------------------------------------------------------'

        # 클래스 별로 전체 train data를 한번에 input으로 하여 데이터 generate 진행
        G_x1, G_y1 = Deep.Borderline_Agumentation(encoder, decoder, Train_x, Train_y, 'enc_190.pth', 'dec_190.pth', 900,k)
        G_x2, G_y2 = Deep.Borderline_Agumentation(encoder, decoder, Train_x, Train_y, 'enc_190.pth', 'dec_190.pth', 800,k)
        G_x3, G_y3 = Deep.Borderline_Agumentation(encoder, decoder, Train_x, Train_y, 'enc_190.pth', 'dec_190.pth', 800,k)
        G_x4, G_y4 = Deep.Borderline_Agumentation(encoder, decoder, Train_x, Train_y, 'enc_190.pth', 'dec_190.pth', 800,k)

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
    df_1.to_csv('C:/Users/com/Desktop/pytorch/save_performance/DeepSMOTE/precision_recall_f1/Border_Deep_perform(S).csv',
                index=False, header=False)

    # confusion matrix 저장
    Confusion_Result = np.array(Confusion_Result)
    Confusion_Result = Confusion_Result.reshape((-1, 7))
    df_2 = pd.DataFrame(Confusion_Result)
    df_2.to_csv('C:/Users/com/Desktop/pytorch/save_performance/DeepSMOTE/confusion/Border_Deep_confusion(S).csv',
                index=False, header=False)

    total_test_time = time.time() - total_start_time
    print('총 실험 소요된 시간 ... : {:.2f}'.format(total_test_time))

    return Perform_Result, Confusion_Result

def Border_DeepSMOTE_experiment_M(Major_x,Major_y,S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y,device,exper_epoch,k):
    total_start_time = time.time()

    Perform_Result = []
    Confusion_Result = []

    encoder = Deep.Encoder4().to(device)
    decoder = Deep.Decoder4().to(device)

    for i in range(exper_epoch):
        print(i + 1, " 번째 M_ DeepSMOTE 현재 실험 진행중입니다 ==============================================================")

        '# Data setting----------------------------------------------------------------------------------------------------'
        # mj shuffle
        np.random.shuffle(Major_x)

        Train_x, Train_y, Test_x, Test_y = Cnn.One_all_data_split(Major_x, Major_y, S_Minor_x, S_Minor_y, W_Minor_x, W_Minor_y, 7, 7, 1)

        # trainset,testset,train_loader,test_loader = Cnn.OneD_Data_loader(Train_x,Train_y,Test_x,Test_y,16,32,1)
        trainset, train_loader = Cnn.OneD_Data_trainloader(Train_x, Train_y, 32, 1)

        # epochs,batch_size,train_x,train_y,train_loader - deepsmote train과 모델 save할때만 씀
        Deep.Train_save(encoder, decoder, 0.0005, 191, 32, Train_x, Train_y, train_loader, 0.8)

        '# Augmentation(by deepsmote)-------------------------------------------------------------------------------------------'

        # 클래스 별로 전체 train data를 한번에 input으로 하여 데이터 generate 진행 -> gpu 부족으로 1200개씩 나눠서 데이터 generate 진행
        G_x1, G_y1 = Deep.Borderline_Agumentation(encoder, decoder, Train_x, Train_y, 'enc_190.pth', 'dec_190.pth', 900,k)
        G_x2, G_y2 = Deep.Borderline_Agumentation(encoder, decoder, Train_x, Train_y, 'enc_190.pth', 'dec_190.pth', 800,k)
        G_x3, G_y3 = Deep.Borderline_Agumentation(encoder, decoder, Train_x, Train_y, 'enc_190.pth', 'dec_190.pth', 800,k)
        G_x4, G_y4 = Deep.Borderline_Agumentation(encoder, decoder, Train_x, Train_y, 'enc_190.pth', 'dec_190.pth', 800,k)

        G_x = np.concatenate((G_x1, G_x2, G_x3, G_x4))
        G_y = np.concatenate((G_y1, G_y2, G_y3, G_y4))

        # augmentation
        Sum_Train_x = np.concatenate((Train_x, G_x))
        Sum_Train_y = np.concatenate((Train_y, G_y))

        # Data loader
        trainset, testset, train_loader, test_loader = Cnn.OneD_Data_loader(Sum_Train_x, Sum_Train_y, Test_x, Test_y,64, 32, 1)

        'action-------------------------------------------------------------------------------------------------------------'
        # CNN 구조 불러오기
        cnn = Cnn.OneD_CNN_first().to(device)

        # Train ~ eval 까지 한번에
        confusion, precision, recall, f1 = Cnn.train_eval(train_loader, test_loader, cnn, 1e-4, 30)

        perform = [precision, recall, f1]

        Perform_Result.append(perform)
        Confusion_Result.append(confusion)

    # presicison, recall, f1 저장
    Perform_Result = np.array(Perform_Result)
    df_1 = pd.DataFrame(Perform_Result)
    df_1.to_csv('C:/Users/com/Desktop/pytorch/save_performance/DeepSMOTE/precision_recall_f1/Border_Deep_perform(M).csv',
                index=False, header=False)

    # confusion matrix 저장
    Confusion_Result = np.array(Confusion_Result)
    Confusion_Result = Confusion_Result.reshape((-1, 7))
    df_2 = pd.DataFrame(Confusion_Result)
    df_2.to_csv('C:/Users/com/Desktop/pytorch/save_performance/DeepSMOTE/confusion/Border_Deep_confusion_matrix(M).csv',
                index=False, header=False)

    total_test_time = time.time() - total_start_time
    print('총 실험 소요된 시간 ... : {:.2f}'.format(total_test_time))

    return Perform_Result, Confusion_Result

def Border_DeepSMOTE_experiment_W(Major_x,Major_y,S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y,device,exper_epoch,k):
    total_start_time = time.time()

    Perform_Result = []
    Confusion_Result = []

    encoder = Deep.Encoder4().to(device)
    decoder = Deep.Decoder4().to(device)

    for i in range(exper_epoch):
        print(i + 1, " 번째 W_ DeepSMOTE 현재 실험 진행중입니다 ==============================================================")

        '# Data setting----------------------------------------------------------------------------------------------------'
        # mj shuffle
        np.random.shuffle(Major_x)

        Train_x, Train_y, Test_x, Test_y = Cnn.One_all_data_split(Major_x, Major_y, S_Minor_x, S_Minor_y, W_Minor_x, W_Minor_y, 7, 7, 1)

        # trainset,testset,train_loader,test_loader = Cnn.OneD_Data_loader(Train_x,Train_y,Test_x,Test_y,16,32,1)
        trainset, train_loader = Cnn.OneD_Data_trainloader(Train_x, Train_y, 32, 1)

        # epochs,batch_size,train_x,train_y,train_loader - deepsmote train과 모델 save할때만 씀
        Deep.Train_save(encoder, decoder, 0.0005, 191, 32, Train_x, Train_y,train_loader, 0.8)

        '# Augmentation(by deepsmote)-------------------------------------------------------------------------------------------'

        # 클래스 별로 전체 train data를 한번에 input으로 하여 데이터 generate 진행
        G_x1, G_y1 = Deep.Borderline_Agumentation(encoder, decoder, Train_x, Train_y, 'enc_190.pth', 'dec_190.pth', 900,k)
        G_x2, G_y2 = Deep.Borderline_Agumentation(encoder, decoder, Train_x, Train_y, 'enc_190.pth', 'dec_190.pth', 800,k)
        G_x3, G_y3 = Deep.Borderline_Agumentation(encoder, decoder, Train_x, Train_y, 'enc_190.pth', 'dec_190.pth', 800,k)
        G_x4, G_y4 = Deep.Borderline_Agumentation(encoder, decoder, Train_x, Train_y, 'enc_190.pth', 'dec_190.pth', 800,k)


        G_x = np.concatenate((G_x1, G_x2, G_x3, G_x4))
        G_y = np.concatenate((G_y1, G_y2, G_y3, G_y4))

        #augmentation
        Sum_Train_x = np.concatenate((Train_x, G_x))
        Sum_Train_y = np.concatenate((Train_y, G_y))

        #Data loader
        trainset,testset,train_loader,test_loader = Cnn.OneD_Data_loader(Sum_Train_x,Sum_Train_y,Test_x,Test_y,64,32,1)

        'action-------------------------------------------------------------------------------------------------------------'
        # CNN 구조 불러오기
        cnn = Cnn.OneD_CNN_first().to(device)

        # Train ~ eval 까지 한번에
        confusion, precision, recall, f1 = Cnn.train_eval(train_loader, test_loader, cnn, 1e-4, 30)

        perform = [precision, recall, f1]

        Perform_Result.append(perform)
        Confusion_Result.append(confusion)

    # presicison, recall, f1 저장
    Perform_Result = np.array(Perform_Result)
    df_1 = pd.DataFrame(Perform_Result)
    df_1.to_csv('C:/Users/com/Desktop/pytorch/save_performance/DeepSMOTE/precision_recall_f1/Border_Deep_perform(W).csv', index=False,header=False)

    # confusion matrix 저장
    Confusion_Result = np.array(Confusion_Result)
    Confusion_Result = Confusion_Result.reshape((-1, 7))
    df_2 = pd.DataFrame(Confusion_Result)
    df_2.to_csv('C:/Users/com/Desktop/pytorch/save_performance/DeepSMOTE/confusion/Border_Deep_confusion_matrix(W).csv', index=False,header=False)

    total_test_time = time.time() - total_start_time
    print('총 실험 소요된 시간 ... : {:.2f}'.format(total_test_time))

    return Perform_Result, Confusion_Result


