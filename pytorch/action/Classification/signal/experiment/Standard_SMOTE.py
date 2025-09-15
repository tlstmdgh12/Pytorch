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
from sklearn.neighbors import NearestNeighbors
from matplotlib import pyplot as plt
from sklearn.metrics import accuracy_score, f1_score,precision_score, recall_score, confusion_matrix
torch.cuda.empty_cache() #gpu 캐시 데이터 삭제 - gpu out-of-memory 해결
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

'========================================================================='
'===== SMOTE 계열들은 Structure, setting, exper 구분하지 않고 한번에 진행 ====='
'========================================================================='

def Get_minor_class(train_x,train_y,c):
    x_class = train_x[train_y == c]  #x_class -> c랑 label이 같은 데이터에서 x 데이터 추출
    y_class = train_y[train_y == c]  #y_class -> c랑 label이 같은 데이터에서 y 데이터 추출

    return x_class, y_class
    # return xclass, yclass

def G_SM1(X, y, k, n_to_sample, cl):
    # fitting the model
    nn = NearestNeighbors(n_neighbors=k, n_jobs=1)
    nn.fit(X)
    dist, ind = nn.kneighbors(X)

    # generating samples
    base_indices = np.random.choice(list(range(len(X))), n_to_sample)
    neighbor_indices = np.random.choice(list(range(1, k)), n_to_sample)

    X_base = X[base_indices]
    X_neighbor = X[ind[base_indices, neighbor_indices]]

    samples = X_base + np.multiply(np.random.rand(n_to_sample, 1),
                                   X_neighbor - X_base)

    # use 10 as label because 0 to 9 real classes and 1 fake/smoted = 10
    return samples, [cl] * n_to_sample

def Stand_SMOTE_experiment_S(Major_x,Major_y,S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y,device,exper_epoch,k):
    total_start_time = time.time()

    Perform_Result = []
    Confusion_Result = []

    for i in range(exper_epoch):
        print(i + 1, "번째 기본_S_SMOTE 현재 실험 진행중입니다 ==============================================================")


        # 각 major,minor train,test 비율, 시간(초)
        Train_x, Train_y, Test_x, Test_y = Cnn.One_all_data_split(Major_x, Major_y, S_Minor_x, S_Minor_y, W_Minor_x, W_Minor_y, 7, 7, 1)  # 50,1

        'Generated data ---------------------------------------------------------------------------------------------------------'
        labels = [0, 1, 2, 3, 4, 5, 6]
        label_num = []

        generated_x = []
        generated_y = []

        for i in range(len(labels)):
            label = np.where(Train_y == labels[i])
            num = len(label[0])
            label_num.append(num)

        for i in range(1, len(labels)):
            xclass, yclass = Get_minor_class(Train_x, Train_y, i)
            xsamp, ysamp = G_SM1(xclass, yclass, k, 3300, i)
            ysamp = np.array(ysamp)

            generated_x.append(xsamp)
            generated_y.append(ysamp)

        G_x = np.vstack(generated_x)
        G_y = np.hstack(generated_y)

        # augmentation
        Sum_Train_x = np.concatenate((Train_x, G_x))
        Sum_Train_y = np.concatenate((Train_y, G_y))

        # data_loader
        train_loader, test_loader = Cnn.OneD_Data_loader(Sum_Train_x, Sum_Train_y, Test_x, Test_y,
                                                                            64, 32, 1)

        'Lincls----------------------------------------------------------------------------------------------------------'
        # CNN 구조 불러오기
        cnn = Cnn.OneD_CNN_first().to(device)

        # Train ~ eval 까지 한번에
        confusion, precision, recall, f1 = Cnn.train_eval(train_loader, test_loader, cnn, 1e-4, 10)

        perform = [precision, recall, f1]

        Perform_Result.append(perform)
        Confusion_Result.append(confusion)

    # presicison, recall, f1 저장
    Perform_Result = np.array(Perform_Result)
    df_1 = pd.DataFrame(Perform_Result)
    df_1.to_csv('C:/Users/com/Desktop/pytorch/save_performance/Standard_SMOTE/precision_recall_f1/SMOTE_perform(S)_new_2.csv',
                index=False, header=False)

    # confusion matrix 저장
    Confusion_Result = np.array(Confusion_Result)
    Confusion_Result = Confusion_Result.reshape((-1, 7))
    df_2 = pd.DataFrame(Confusion_Result)
    df_2.to_csv('C:/Users/com/Desktop/pytorch/save_performance/Standard_SMOTE/confusion/SMOTE_confusion_matrix(S)_new_2.csv',
        index=False, header=False)

    total_test_time = time.time() - total_start_time
    print('총 실험 소요된 시간 ... : {:.2f}'.format(total_test_time))


    return Perform_Result, Confusion_Result

def Stand_SMOTE_experiment_M(Major_x,Major_y,S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y,device,exper_epoch,k):
    total_start_time = time.time()

    Perform_Result = []
    Confusion_Result = []

    for i in range(exper_epoch):
        print(i + 1, "번째 기본_M_SMOTE 현재 실험 진행중입니다 ==============================================================")

        np.random.shuffle(Major_x)

        # 각 major,minor train,test 비율, 시간(초)
        Train_x, Train_y, Test_x, Test_y = Cnn.One_all_data_split(Major_x, Major_y, S_Minor_x, S_Minor_y, W_Minor_x,
                                                                  W_Minor_y, 7, 7, 1)  # 50,1

        'Generated data ---------------------------------------------------------------------------------------------------------'
        labels = [0, 1, 2, 3, 4, 5, 6]
        label_num = []

        generated_x = []
        generated_y = []

        for i in range(len(labels)):
            label = np.where(Train_y == labels[i])
            num = len(label[0])
            label_num.append(num)

        for i in range(1, len(labels)):
            xclass, yclass = Get_minor_class(Train_x, Train_y, i)
            # xclass = xclass.detach().numpy()
            # xclass = xclass.numpy()

            # n = (label_num[0] - label_num[i])  # 생성된 샘플 데이터와 원본 데이터를 합산한 데이터의 개수를 원본 major 갯수에 동일하게 하기 위해서
            xsamp, ysamp = G_SM1(xclass, yclass, k, 3300, i)
            ysamp = np.array(ysamp)

            generated_x.append(xsamp)
            generated_y.append(ysamp)

        G_x = np.vstack(generated_x)
        G_y = np.hstack(generated_y)

        # augmentation
        Sum_Train_x = np.concatenate((Train_x, G_x))
        Sum_Train_y = np.concatenate((Train_y, G_y))

        # data_loader
        train_loader, test_loader = Cnn.OneD_Data_loader(Sum_Train_x, Sum_Train_y, Test_x, Test_y,
                                                                            64, 32, 1)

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
    df_1.to_csv(
        'C:/Users/com/Desktop/pytorch/save_performance/Standard_SMOTE/precision_recall_f1/SMOTE_perform(M)_new_2.csv',
        index=False, header=False)

    # confusion matrix 저장
    Confusion_Result = np.array(Confusion_Result)
    Confusion_Result = Confusion_Result.reshape((-1, 7))
    df_2 = pd.DataFrame(Confusion_Result)
    df_2.to_csv(
        'C:/Users/com/Desktop/pytorch/save_performance/Standard_SMOTE/confusion/SMOTE_confusion_matrix(M)_new_2.csv',
        index=False, header=False)

    total_test_time = time.time() - total_start_time
    print('총 실험 소요된 시간 ... : {:.2f}'.format(total_test_time))

    return Perform_Result, Confusion_Result

def Stand_SMOTE_experiment_W(Major_x,Major_y,S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y,device,exper_epoch,k):
    total_start_time = time.time()

    Perform_Result = []
    Confusion_Result = []

    for i in range(exper_epoch):
        print(i + 1, "번째 기본_W_SMOTE 현재 실험 진행중입니다 ==============================================================")

        np.random.shuffle(Major_x)

        # 각 major,minor train,test 비율, 시간(초)
        Train_x, Train_y, Test_x, Test_y = Cnn.One_all_data_split(Major_x, Major_y, S_Minor_x, S_Minor_y, W_Minor_x, W_Minor_y, 7, 7, 1)  # 50,1

        'Generated data ---------------------------------------------------------------------------------------------------------'
        labels = [0,1,2,3,4,5,6]
        label_num = []

        generated_x = []
        generated_y = []

        for i in range(len(labels)):
            label = np.where(Train_y == labels[i])
            num = len(label[0])
            label_num.append(num)

        for i in range(1, len(labels)):
            xclass, yclass = Get_minor_class(Train_x, Train_y, i)
            # xclass = xclass.detach().numpy()
            # xclass = xclass.numpy()

            # n = (label_num[0] - label_num[i])  # 생성된 샘플 데이터와 원본 데이터를 합산한 데이터의 개수를 원본 major 갯수에 동일하게 하기 위해서
            xsamp, ysamp = G_SM1(xclass, yclass, k, 3300, i)
            ysamp = np.array(ysamp)

            generated_x.append(xsamp)
            generated_y.append(ysamp)

        G_x = np.vstack(generated_x)
        G_y = np.hstack(generated_y)

        #augmentation
        Sum_Train_x = np.concatenate((Train_x, G_x))
        Sum_Train_y = np.concatenate((Train_y, G_y))

        #data_loader
        train_loader,test_loader = Cnn.OneD_Data_loader(Sum_Train_x,Sum_Train_y,Test_x,Test_y,64,32, 1)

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
    df_1.to_csv('C:/Users/com/Desktop/pytorch/save_performance/Standard_SMOTE/precision_recall_f1/SMOTE_perform(W)_new_2.csv', index=False,header=False)

    # confusion matrix 저장
    Confusion_Result = np.array(Confusion_Result)
    Confusion_Result = Confusion_Result.reshape((-1, 7))
    df_2 = pd.DataFrame(Confusion_Result)
    df_2.to_csv('C:/Users/com/Desktop/pytorch/save_performance/Standard_SMOTE/confusion/SMOTE_confusion_matrix(W)_new_2.csv', index=False,header=False)

    total_test_time = time.time() - total_start_time
    print('총 실험 소요된 시간 ... : {:.2f}'.format(total_test_time))

    return Perform_Result, Confusion_Result



def ex_G_SM1(X, y, k, n_to_sample, cl):
    # fitting the model
    nn = NearestNeighbors(n_neighbors=k, n_jobs=1)
    nn.fit(X)
    dist, ind = nn.kneighbors(X)

    # generating samples
    base_indices = np.random.choice(list(range(len(X))), n_to_sample)
    neighbor_indices = np.random.choice(list(range(1, k)), n_to_sample)

    X_base = X[base_indices]
    X_neighbor = X[ind[base_indices, neighbor_indices]]

    samples = X_base + np.multiply(np.random.rand(n_to_sample, 1),
                                   X_neighbor - X_base)

    # use 10 as label because 0 to 9 real classes and 1 fake/smoted = 10
    return samples, [cl] * n_to_sample

def ex_Stand_SMOTE_experiment_S(Major_x,Major_y,S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y,device,exper_epoch,k):
    total_start_time = time.time()

    Perform_Result = []
    Confusion_Result = []

    for i in range(exper_epoch):
        print(i + 1, "번째 기본_S_SMOTE 현재 실험 진행중입니다 ==============================================================")


        # 각 major,minor train,test 비율, 시간(초)
        Train_x, Train_y, Test_x, Test_y = Cnn.One_all_data_split(Major_x, Major_y, S_Minor_x, S_Minor_y, W_Minor_x, W_Minor_y, 7, 7, 1)  # 50,1

        'Generated data ---------------------------------------------------------------------------------------------------------'
        labels = [0, 1, 2, 3, 4, 5, 6]
        label_num = []

        generated_x = []
        generated_y = []

        for i in range(len(labels)):
            label = np.where(Train_y == labels[i])
            num = len(label[0])
            label_num.append(num)

        for i in range(1, len(labels)):
            xclass, yclass = Get_minor_class(Train_x, Train_y, 1)
            # xclass = xclass.detach().numpy()
            # xclass = xclass.numpy()

            # n = (label_num[0] - label_num[i])  # 생성된 샘플 데이터와 원본 데이터를 합산한 데이터의 개수를 원본 major 갯수에 동일하게 하기 위해서
            xsamp, ysamp = G_SM1(xclass, yclass, 5, 3300, i)
            ysamp = np.array(ysamp)

            generated_x.append(xsamp)
            generated_y.append(ysamp)

        G_x = np.vstack(generated_x)
        G_y = np.hstack(generated_y)

        # augmentation
        Sum_Train_x = np.concatenate((Train_x, G_x))
        Sum_Train_y = np.concatenate((Train_y, G_y))

        # data_loader
        trainset, testset, train_loader, test_loader = Cnn.Data_loader(Sum_Train_x, Sum_Train_y, Test_x, Test_y,
                                                                            64, 32, 1)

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
    df_1.to_csv('C:/Users/com/Desktop/pytorch/save_performance/Standard_SMOTE/precision_recall_f1/SMOTE_perform(S)_K_15.csv',
                index=False, header=False)

    # confusion matrix 저장
    Confusion_Result = np.array(Confusion_Result)
    Confusion_Result = Confusion_Result.reshape((-1, 7))
    df_2 = pd.DataFrame(Confusion_Result)
    df_2.to_csv('C:/Users/com/Desktop/pytorch/save_performance/Standard_SMOTE/confusion/SMOTE_confusion_matrix(S)_K_15.csv',
        index=False, header=False)

    total_test_time = time.time() - total_start_time
    print('총 실험 소요된 시간 ... : {:.2f}'.format(total_test_time))


    return Perform_Result, Confusion_Result

def Stand_SMOTE_experiment_S_auc(Major_x,Major_y,S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y,device,exper_epoch,k):
    total_start_time = time.time()

    Perform_Result = []
    Confusion_Result = []

    for i in range(exper_epoch):
        print(i + 1, "번째 기본_S_SMOTE 현재 실험 진행중입니다 ==============================================================")


        # 각 major,minor train,test 비율, 시간(초)
        Train_x, Train_y, Test_x, Test_y = Cnn.One_all_data_split(Major_x, Major_y, S_Minor_x, S_Minor_y, W_Minor_x, W_Minor_y, 7, 7, 1)  # 50,1

        'Generated data ---------------------------------------------------------------------------------------------------------'
        labels = [0, 1, 2, 3, 4, 5, 6]
        label_num = []

        generated_x = []
        generated_y = []

        for i in range(len(labels)):
            label = np.where(Train_y == labels[i])
            num = len(label[0])
            label_num.append(num)

        for i in range(1, len(labels)):
            xclass, yclass = Get_minor_class(Train_x, Train_y, i)
            xsamp, ysamp = G_SM1(xclass, yclass, k, 3300, i)
            ysamp = np.array(ysamp)

            generated_x.append(xsamp)
            generated_y.append(ysamp)

        G_x = np.vstack(generated_x)
        G_y = np.hstack(generated_y)

        # augmentation
        Sum_Train_x = np.concatenate((Train_x, G_x))
        Sum_Train_y = np.concatenate((Train_y, G_y))

        # data_loader
        train_loader, test_loader = Cnn.OneD_Data_loader(Sum_Train_x, Sum_Train_y, Test_x, Test_y,
                                                                            64, 32, 1)

        'Lincls----------------------------------------------------------------------------------------------------------'
        # CNN 구조 불러오기
        cnn = Cnn.OneD_CNN_first().to(device)

        # Train ~ eval 까지 한번에
        confusion, precision, recall, f1 = Cnn.train_eval_auc(train_loader, test_loader, cnn, 1e-4, 10)

        perform = [precision, recall, f1]

        Perform_Result.append(perform)
        Confusion_Result.append(confusion)

    # presicison, recall, f1 저장
    Perform_Result = np.array(Perform_Result)
    df_1 = pd.DataFrame(Perform_Result)
    df_1.to_csv('C:/Users/com/Desktop/pytorch/save_performance/Standard_SMOTE/precision_recall_f1/SMOTE_perform(S)_new_2.csv',
                index=False, header=False)

    # confusion matrix 저장
    Confusion_Result = np.array(Confusion_Result)
    Confusion_Result = Confusion_Result.reshape((-1, 7))
    df_2 = pd.DataFrame(Confusion_Result)
    df_2.to_csv('C:/Users/com/Desktop/pytorch/save_performance/Standard_SMOTE/confusion/SMOTE_confusion_matrix(S)_new_2.csv',
        index=False, header=False)

    total_test_time = time.time() - total_start_time
    print('총 실험 소요된 시간 ... : {:.2f}'.format(total_test_time))


    return Perform_Result, Confusion_Result



'# 아래는 action'
'S action --------------------------------------------------------------------------------------------------------------'
# #data load
# Major_x,Major_y=load.ONE_sample_Read('D:/Data/signal_data/array/normalization/10240')
#
# Major_x = Major_x[:48]
# Major_y = Major_y[:48]
#
# # minor 로드 / sample 갯수 10240 - (4850/3000), 5120 - (9700/6000), 2560 -(19400/12000)
# S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y=load.ONE_mi_sample_Read('D:/Data/signal_data/csv/normalization/10240',1,48,48*2,10240,42) #97,3
#
#
# Stand_SMOTE_perform_S,Stand_SMOTE_confusion_S = Stand_SMOTE_experiment_S_auc(Major_x,Major_y,S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y,device,1,5)

# #
# 'M action --------------------------------------------------------------------------------------------------------------'
# #data load
# Major_x,Major_y=load.ONE_sample_Read('D:/Data/signal_data/array/normalization/10240')
#
# Major_x = Major_x[:4800]
# Major_y = Major_y[:4800]
#
# # minor 로드 / sample 갯수 10240 - (4850/3000), 5120 - (9700/6000), 2560 -(19400/12000)
# S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y=load.ONE_mi_sample_Read('D:/Data/signal_data/csv/normalization/10240',1,64,64*2,10240,42) #97,3
#
#
# Stand_SMOTE_perform_M,Stand_SMOTE_confusion_M = Stand_SMOTE_experiment_M(Major_x,Major_y,S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y,device,10,5)
#
#
#
# 'W action --------------------------------------------------------------------------------------------------------------'
# #data load
# Major_x,Major_y=load.ONE_sample_Read('D:/Data/signal_data/array/normalization/10240')
#
# Major_x = Major_x[:4800]
# Major_y = Major_y[:4800]
#
# # minor 로드 / sample 갯수 10240 - (4850/3000), 5120 - (9700/6000), 2560 -(19400/12000)
# S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y=load.ONE_mi_sample_Read('D:/Data/signal_data/csv/normalization/10240',1,96,96*2,10240,42) #97,3
#
#
# Stand_SMOTE_perform_W,Stand_SMOTE_confusion_W = Stand_SMOTE_experiment_W(Major_x,Major_y,S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y,device,10,5)
#
#
#













