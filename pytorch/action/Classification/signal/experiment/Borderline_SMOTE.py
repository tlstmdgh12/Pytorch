import model.structure.CNN as Cnn
import model.structure.DeepSMOTE as Deep
import load.Data_load as load
import collections
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset
import numpy as np
from sklearn.neighbors import NearestNeighbors
from torchsummary import summary
import pandas as pd
import time
import os
import matplotlib.pyplot as plt
torch.cuda.empty_cache() #gpu 캐시 데이터 삭제 - gpu out-of-memory 해결
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

'========================================================================='
'==== SMOTE 계열들은 Structure, setting, exper 구분하지 않고 한번에 진행 ======'
'========              실험 1회 소요시간 : ?.?분       ======================'
'========================================================================'



#실질적으로 데이터 생성하는 코드(oversampling 진행하는 코드)
def Border_oversampling(Train_x, minor_danger, k, n_to_sample, cl):
    # fitting the model
    knn = NearestNeighbors(n_neighbors=k+1, n_jobs=1)
    knn.fit(Train_x)
    k_dist, k_ind = knn.kneighbors(Train_x)

    minor_k_ind = k_ind[minor_danger]

    # generating samples
    base_indices = np.random.choice(list(range(len(minor_k_ind))), n_to_sample)
    neighbor_indices = np.random.choice(list(range(1, k+1)), n_to_sample)

    X_base_indices = minor_danger[base_indices]
    X_base = Train_x[X_base_indices]

    X_neighbor_indices = minor_k_ind[base_indices, neighbor_indices]
    X_neighbor = Train_x[X_neighbor_indices]

    samples = X_base + np.multiply(np.random.rand(n_to_sample, 1), X_neighbor - X_base)

    # use 10 as label because 0 to 9 real classes and 1 fake/smoted = 10
    return samples, [cl] * n_to_sample

def Border_S(Major_x,Major_y,S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y,device,exper_epoch,k):
    total_start_time = time.time()

    Perform_Result = []
    Confusion_Result = []

    for i in range(exper_epoch):
        print(i + 1, "번째 Border_S_ 현재 실험 진행중입니다 ==============================================================")

        # 각 major,minor train,test 비율, 시간(초)
        Train_x, Train_y, Test_x, Test_y = Cnn.One_all_data_split(Major_x, Major_y, S_Minor_x, S_Minor_y, W_Minor_x, W_Minor_y, 7, 7, 1)  # 50,1

        'Generated data ---------------------------------------------------------------------------------------------------------'
        # 각 클래스별 데이터 갯수 확인
        labels = [0, 1, 2, 3, 4, 5, 6]
        label_num = []

        # 생성되는 x,y 저장
        generated_x = []
        generated_y = []

        for i in range(len(labels)):
            label = np.where(Train_y == labels[i])
            num = len(label[0])
            label_num.append(num)

        ## borderline 계산용 -----------------------------------------------------------
        for i in range(1, len(labels)):

            # minor 클래스만 따로 분리하기 위해서 인덱스를 구함
            minor_index = np.where(Train_y == i)[0]

            # 모든 클래스에 대해서 이웃 계산
            nn = NearestNeighbors(n_neighbors=k + 1, n_jobs=1)
            nn.fit(Train_x)
            dist, ind = nn.kneighbors(Train_x)  # 모든 클래스에 대한 이웃
            ind = ind[:, 1:]
            knn_ind = ind[minor_index]  # 모든 클래스의 이웃 중 minor 클래스의 이웃만 따로 분리

            # 요소값을 찾기 위해서 array->list로, array로만 하면 (x,y)중 하나 있어도 있다고 판단함
            minor_index_list = minor_index.tolist()
            knn_ind_list = knn_ind.tolist()

            knn_minor_list = []  # 이웃 중 minority인 이웃의 수를 계산하기 위한 list

            # knn_ind_list의 각 요소값들이 이웃이면 1 아니면 0으로 표현
            for g in knn_ind_list:
                for j in g:
                    if j in minor_index_list:
                        knn_minor_list.append(1)
                    else:
                        knn_minor_list.append(0)

            knn_minor = np.array(knn_minor_list)
            knn_minor = knn_minor.reshape(-1, k)
            knn_minor_sum = knn_minor.sum(axis=1)  # 이웃이 minority인 갯수

            danger_index = np.where((knn_minor_sum >=1) & (knn_minor_sum < 5))[0]  # danger한 지역 인덱스
            # my_danger_index = np.where((knn_minor_sum >= 1) & (knn_minor_sum < k))[0]  # danger한 지역 인덱스

            minor_danger = minor_index[danger_index]  # minor index 중 danger에 위치한 index

            danger_class = Train_x[minor_danger]
            yclass = Train_y[minor_index[danger_index]]

            # n = (label_num[0] - label_num[i]) # 생성할 데이터 갯수
            if len(danger_class) == 1:
                xsamp, ysamp = Border_oversampling(Train_x, minor_danger, 1, 3250, i)
                ysamp = np.array(ysamp)

            if len(danger_class) == 2:
                xsamp, ysamp = Border_oversampling(Train_x, minor_danger, 2, 3250, i)
                ysamp = np.array(ysamp)

            if len(danger_class) == 3:
                xsamp, ysamp = Border_oversampling(Train_x, minor_danger, 3, 3250, i)
                ysamp = np.array(ysamp)

            if len(danger_class) == 4:
                xsamp, ysamp = Border_oversampling(Train_x, minor_danger, 4, 3250, i)
                ysamp = np.array(ysamp)

            if len(danger_class) >= 5:
                xsamp, ysamp = Border_oversampling(Train_x, minor_danger, k, 3250, i)
                ysamp = np.array(ysamp)

                generated_x.append(xsamp)
                generated_y.append(ysamp)

        G_x = np.vstack(generated_x)
        G_y = np.hstack(generated_y)

        # augmentation
        Sum_Train_x = np.concatenate((Train_x, G_x))
        Sum_Train_y = np.concatenate((Train_y, G_y))

        # data_loader
        train_loader, test_loader = Cnn.OneD_Data_loader(Sum_Train_x, Sum_Train_y, Test_x, Test_y, 64, 32, 1)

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
    df_1.to_csv('C:/Users/com/Desktop/pytorch/save_performance/Border_SMOTE/precision_recall_f1/Border_SMOTE_perform(S)_new.csv',index=False, header=False)

    # confusion matrix 저장
    Confusion_Result = np.array(Confusion_Result)
    Confusion_Result = Confusion_Result.reshape((-1, 7))
    df_2 = pd.DataFrame(Confusion_Result)
    df_2.to_csv('C:/Users/com/Desktop/pytorch/save_performance/Border_SMOTE/confusion/Border_SMOTE_confusion_matrix(S)_new.csv',
                index=False, header=False)

    total_test_time = time.time() - total_start_time
    print('총 실험 소요된 시간 ... : {:.2f}'.format(total_test_time))

    return Perform_Result, Confusion_Result

def Border_M(Major_x,Major_y,S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y,device,exper_epoch,k):
    total_start_time = time.time()

    Perform_Result = []
    Confusion_Result = []

    for i in range(exper_epoch):
        print(i + 1, "번째 Border_M 현재 실험 진행중입니다 ==============================================================")

        # 각 major,minor train,test 비율, 시간(초)
        Train_x, Train_y, Test_x, Test_y = Cnn.One_all_data_split(Major_x, Major_y, S_Minor_x, S_Minor_y, W_Minor_x, W_Minor_y, 7, 7, 1)  # 50,1

        'Generated data ---------------------------------------------------------------------------------------------------------'
        # 각 클래스별 데이터 갯수 확인
        labels = [0, 1, 2, 3, 4, 5, 6]
        label_num = []

        # 생성되는 x,y 저장
        generated_x = []
        generated_y = []

        for i in range(len(labels)):
            label = np.where(Train_y == labels[i])
            num = len(label[0])
            label_num.append(num)

        ## borderline 계산용 -----------------------------------------------------------
        for i in range(1, len(labels)):

            # minor 클래스만 따로 분리하기 위해서 인덱스를 구함
            minor_index = np.where(Train_y == i)[0]

            # 모든 클래스에 대해서 이웃 계산
            nn = NearestNeighbors(n_neighbors=k + 1, n_jobs=1)
            nn.fit(Train_x)
            dist, ind = nn.kneighbors(Train_x)  # 모든 클래스에 대한 이웃
            ind = ind[:, 1:]
            knn_ind = ind[minor_index]  # 모든 클래스의 이웃 중 minor 클래스의 이웃만 따로 분리

            # 요소값을 찾기 위해서 array->list로, array로만 하면 (x,y)중 하나 있어도 있다고 판단함
            minor_index_list = minor_index.tolist()
            knn_ind_list = knn_ind.tolist()

            knn_minor_list = []  # 이웃 중 minority인 이웃의 수를 계산하기 위한 list

            # knn_ind_list의 각 요소값들이 이웃이면 1 아니면 0으로 표현
            for g in knn_ind_list:
                for j in g:
                    if j in minor_index_list:
                        knn_minor_list.append(1)
                    else:
                        knn_minor_list.append(0)

            knn_minor = np.array(knn_minor_list)
            knn_minor = knn_minor.reshape(-1, k)
            knn_minor_sum = knn_minor.sum(axis=1)  # 이웃이 minority인 갯수

            danger_index = np.where((knn_minor_sum >=1) & (knn_minor_sum < 5))[0]  # danger한 지역 인덱스
            # my_danger_index = np.where((knn_minor_sum >= 1) & (knn_minor_sum < k))[0]  # danger한 지역 인덱스

            minor_danger = minor_index[danger_index]  # minor index 중 danger에 위치한 index

            danger_class = Train_x[minor_danger]
            yclass = Train_y[minor_index[danger_index]]

            # n = (label_num[0] - label_num[i]) # 생성할 데이터 갯수
            if len(danger_class) == 1:
                xsamp, ysamp = Border_oversampling(Train_x, minor_danger, 1, 3250, i)
                ysamp = np.array(ysamp)

            if len(danger_class) == 2:
                xsamp, ysamp = Border_oversampling(Train_x, minor_danger, 2, 3250, i)
                ysamp = np.array(ysamp)

            if len(danger_class) == 3:
                xsamp, ysamp = Border_oversampling(Train_x, minor_danger, 3, 3250, i)
                ysamp = np.array(ysamp)

            if len(danger_class) == 4:
                xsamp, ysamp = Border_oversampling(Train_x, minor_danger, 4, 3250, i)
                ysamp = np.array(ysamp)

            if len(danger_class) >= 5:
                xsamp, ysamp = Border_oversampling(Train_x, minor_danger, k, 3250, i)
                ysamp = np.array(ysamp)

                generated_x.append(xsamp)
                generated_y.append(ysamp)

        G_x = np.vstack(generated_x)
        G_y = np.hstack(generated_y)

        # augmentation
        Sum_Train_x = np.concatenate((Train_x, G_x))
        Sum_Train_y = np.concatenate((Train_y, G_y))

        # data_loader
        train_loader, test_loader = Cnn.OneD_Data_loader(Sum_Train_x, Sum_Train_y, Test_x, Test_y, 64, 32, 1)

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
    df_1.to_csv('C:/Users/com/Desktop/pytorch/save_performance/Border_SMOTE/precision_recall_f1/Border_SMOTE_perform(M)_new.csv',index=False, header=False)

    # confusion matrix 저장
    Confusion_Result = np.array(Confusion_Result)
    Confusion_Result = Confusion_Result.reshape((-1, 7))
    df_2 = pd.DataFrame(Confusion_Result)
    df_2.to_csv('C:/Users/com/Desktop/pytorch/save_performance/Border_SMOTE/confusion/Border_SMOTE_confusion_matrix(M)_new.csv',
                index=False, header=False)

    total_test_time = time.time() - total_start_time
    print('총 실험 소요된 시간 ... : {:.2f}'.format(total_test_time))

    return Perform_Result, Confusion_Result

def Border_M(Major_x,Major_y,S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y,device,exper_epoch,k):

    total_start_time = time.time()

    Perform_Result = []
    Confusion_Result = []

    for i in range(exper_epoch):
        print(i + 1, "번째 Border_W 현재 실험 진행중입니다 ==============================================================")

        # 각 major,minor train,test 비율, 시간(초)
        Train_x, Train_y, Test_x, Test_y = Cnn.One_all_data_split(Major_x, Major_y, S_Minor_x, S_Minor_y, W_Minor_x, W_Minor_y, 7, 7, 1)  # 50,1

        'Generated data ---------------------------------------------------------------------------------------------------------'
        # 각 클래스별 데이터 갯수 확인
        labels = [0, 1, 2, 3, 4, 5, 6]
        label_num = []

        # 생성되는 x,y 저장
        generated_x = []
        generated_y = []

        for i in range(len(labels)):
            label = np.where(Train_y == labels[i])
            num = len(label[0])
            label_num.append(num)

        ## borderline 계산용 -----------------------------------------------------------
        for i in range(1, len(labels)):

            # minor 클래스만 따로 분리하기 위해서 인덱스를 구함
            minor_index = np.where(Train_y == i)[0]

            # 모든 클래스에 대해서 이웃 계산
            nn = NearestNeighbors(n_neighbors=k + 1, n_jobs=1)
            nn.fit(Train_x)
            dist, ind = nn.kneighbors(Train_x)  # 모든 클래스에 대한 이웃
            ind = ind[:, 1:]
            knn_ind = ind[minor_index]  # 모든 클래스의 이웃 중 minor 클래스의 이웃만 따로 분리

            # 요소값을 찾기 위해서 array->list로, array로만 하면 (x,y)중 하나 있어도 있다고 판단함
            minor_index_list = minor_index.tolist()
            knn_ind_list = knn_ind.tolist()

            knn_minor_list = []  # 이웃 중 minority인 이웃의 수를 계산하기 위한 list

            # knn_ind_list의 각 요소값들이 이웃이면 1 아니면 0으로 표현
            for g in knn_ind_list:
                for j in g:
                    if j in minor_index_list:
                        knn_minor_list.append(1)
                    else:
                        knn_minor_list.append(0)

            knn_minor = np.array(knn_minor_list)
            knn_minor = knn_minor.reshape(-1, k)
            knn_minor_sum = knn_minor.sum(axis=1)  # 이웃이 minority인 갯수

            danger_index = np.where((knn_minor_sum >=1) & (knn_minor_sum < 5))[0]  # danger한 지역 인덱스
            # my_danger_index = np.where((knn_minor_sum >= 1) & (knn_minor_sum < k))[0]  # danger한 지역 인덱스

            minor_danger = minor_index[danger_index]  # minor index 중 danger에 위치한 index

            danger_class = Train_x[minor_danger]
            yclass = Train_y[minor_index[danger_index]]

            # n = (label_num[0] - label_num[i]) # 생성할 데이터 갯수
            if len(danger_class) == 1:
                xsamp, ysamp = Border_oversampling(Train_x, minor_danger, 1, 3250, i)
                ysamp = np.array(ysamp)

            if len(danger_class) == 2:
                xsamp, ysamp = Border_oversampling(Train_x, minor_danger, 2, 3250, i)
                ysamp = np.array(ysamp)

            if len(danger_class) == 3:
                xsamp, ysamp = Border_oversampling(Train_x, minor_danger, 3, 3250, i)
                ysamp = np.array(ysamp)

            if len(danger_class) == 4:
                xsamp, ysamp = Border_oversampling(Train_x, minor_danger, 4, 3250, i)
                ysamp = np.array(ysamp)

            if len(danger_class) >= 5:
                xsamp, ysamp = Border_oversampling(Train_x, minor_danger, k, 3250, i)
                ysamp = np.array(ysamp)

                generated_x.append(xsamp)
                generated_y.append(ysamp)

        G_x = np.vstack(generated_x)
        G_y = np.hstack(generated_y)

        # augmentation
        Sum_Train_x = np.concatenate((Train_x, G_x))
        Sum_Train_y = np.concatenate((Train_y, G_y))

        # data_loader
        train_loader, test_loader = Cnn.OneD_Data_loader(Sum_Train_x, Sum_Train_y, Test_x, Test_y, 64, 32, 1)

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
    df_1.to_csv('C:/Users/com/Desktop/pytorch/save_performance/Border_SMOTE/precision_recall_f1/Border_SMOTE_perform(W)_new.csv',index=False, header=False)

    # confusion matrix 저장
    Confusion_Result = np.array(Confusion_Result)
    Confusion_Result = Confusion_Result.reshape((-1, 7))
    df_2 = pd.DataFrame(Confusion_Result)
    df_2.to_csv('C:/Users/com/Desktop/pytorch/save_performance/Border_SMOTE/confusion/Border_SMOTE_confusion_matrix(W)_new.csv',
                index=False, header=False)

    total_test_time = time.time() - total_start_time
    print('총 실험 소요된 시간 ... : {:.2f}'.format(total_test_time))

    return Perform_Result, Confusion_Result


## Minor 데이터 한개의 클래스만 활용하여 SMOTE 진행(개별 class별로 전부 진행) ===================================================

# Minor 데이터에서 각 클래스별로 따로 분리해서 Train data 만들기
def Separate_Minor(All_x,All_y,label):
    minor_index = np.where(All_y == label)[0]

    Minor_x = All_x[minor_index]
    Minor_y = All_y[minor_index]

    Train_x = np.concatenate((Major_x, Minor_x))
    Train_y = np.concatenate((Major_y, Minor_y))

    return Train_x,Train_y

# Minor class 한개로만
def Byclass_borderline_SMOTE(Train_x, Train_y, y , k):

    # 각 클래스별 데이터 갯수 확인
    labels = [0, y]
    label_num = []

    # 생성되는 x,y 저장
    generated_x = []
    generated_y = []

    for i in range(len(labels)):
        label = np.where(Train_y == labels[i])
        num = len(label[0])
        label_num.append(num)

    ## borderline 계산용 -----------------------------------------------------------
    for i in range(1, len(labels)):

        # minor 클래스만 따로 분리하기 위해서 인덱스를 구함
        minor_index = np.where(Train_y == y)[0]

        # 모든 클래스에 대해서 이웃 계산
        nn = NearestNeighbors(n_neighbors=k + 1, n_jobs=1)
        nn.fit(Train_x)
        dist, ind = nn.kneighbors(Train_x)  # 모든 클래스에 대한 이웃
        ind = ind[:, 1:]
        knn_ind = ind[minor_index]  # 모든 클래스의 이웃 중 minor 클래스의 이웃만 따로 분리

        # 요소값을 찾기 위해서 array->list로, array로만 하면 (x,y)중 하나 있어도 있다고 판단함
        minor_index_list = minor_index.tolist()
        knn_ind_list = knn_ind.tolist()

        knn_minor_list = []  # 이웃 중 minority인 이웃의 수를 계산하기 위한 list

        # knn_ind_list의 각 요소값들이 이웃이면 1 아니면 0으로 표현
        for i in knn_ind_list:
            for j in i:
                if j in minor_index_list:
                    knn_minor_list.append(1)
                else:
                    knn_minor_list.append(0)

        knn_minor = np.array(knn_minor_list)
        knn_minor = knn_minor.reshape(-1, k)
        knn_minor_sum = knn_minor.sum(axis=1)  # 이웃이 minority인 갯수

        danger_index = np.where((knn_minor_sum >= k / 2) & (knn_minor_sum < k))[0]  # danger한 지역 인덱스
        minor_danger = minor_index[danger_index]  # minor index 중 danger에 위치한 index

        return knn_minor_sum,danger_index

def EX_Borderline_SMOTE_S(Major_x,Major_y,S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y,device,exper_epoch,k):
    total_start_time = time.time()

    Perform_Result = []
    Confusion_Result = []

    for i in range(exper_epoch):
        print(i + 1, "번째 Border_S_SMOTE 현재 실험 진행중입니다 ==============================================================")

        # 각 major,minor train,test 비율, 시간(초)
        Train_x, Train_y, Test_x, Test_y = Cnn.One_all_data_split(Major_x, Major_y, S_Minor_x, S_Minor_y, W_Minor_x, W_Minor_y, 7, 7, 1)  # 50,1

        'Generated data ---------------------------------------------------------------------------------------------------------'
        # 각 클래스별 데이터 갯수 확인
        labels = [0, 1, 2, 3, 4, 5, 6]
        label_num = []

        # 생성되는 x,y 저장
        generated_x = []
        generated_y = []

        for i in range(len(labels)):
            label = np.where(Train_y == labels[i])
            num = len(label[0])
            label_num.append(num)

        ## borderline 계산용 -----------------------------------------------------------
        for i in range(1, 2):

            # minor 클래스만 따로 분리하기 위해서 인덱스를 구함
            minor_index = np.where(Train_y == 3)[0]

            # 모든 클래스에 대해서 이웃 계산
            nn = NearestNeighbors(n_neighbors=5 + 1, n_jobs=1)
            nn.fit(Train_x)
            dist, ind = nn.kneighbors(Train_x)  # 모든 클래스에 대한 이웃
            ind = ind[:, 1:]
            knn_ind = ind[minor_index]  # 모든 클래스의 이웃 중 minor 클래스의 이웃만 따로 분리

            # 요소값을 찾기 위해서 array->list로, array로만 하면 (x,y)중 하나 있어도 있다고 판단함
            minor_index_list = minor_index.tolist()
            knn_ind_list = knn_ind.tolist()

            knn_minor_list = []  # 이웃 중 minority인 이웃의 수를 계산하기 위한 list

            # knn_ind_list의 각 요소값들이 이웃이면 1 아니면 0으로 표현
            for g in knn_ind_list:
                for j in g:
                    if j in minor_index_list:
                        knn_minor_list.append(1)
                    else:
                        knn_minor_list.append(0)

            knn_minor = np.array(knn_minor_list)
            knn_minor = knn_minor.reshape(-1, 5)
            knn_minor_sum = knn_minor.sum(axis=1)  # 이웃이 minority인 갯수

            danger_index = np.where((knn_minor_sum >= 5 / 2) & (knn_minor_sum < 5))[0]  # danger한 지역 인덱스
            # my_danger_index = np.where((knn_minor_sum >= 1) & (knn_minor_sum < 5))[0]  # danger한 지역 인덱스

            minor_danger = minor_index[danger_index]  # minor index 중 danger에 위치한 index

            if len(minor_danger) >= 5:
                danger_class = Train_x[minor_danger]
                yclass = Train_y[minor_index[danger_index]]

                # n = (label_num[0] - label_num[i]) # 생성할 데이터 갯수
                xsamp, ysamp = Border_oversampling(Train_x, minor_danger, 5, 3200, i)
                ysamp = np.array(ysamp)

            generated_x.append(xsamp)
            generated_y.append(ysamp)

        G_x = np.vstack(generated_x)
        G_y = np.hstack(generated_y)

        # augmentation
        Sum_Train_x = np.concatenate((Train_x, G_x))
        Sum_Train_y = np.concatenate((Train_y, G_y))

        # data_loader
        trainset, testset, train_loader, test_loader = Cnn.OneD_Data_loader(Sum_Train_x, Sum_Train_y, Test_x, Test_y, 64, 32, 1)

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
    df_1.to_csv('C:/Users/com/Desktop/pytorch/save_performance/Border_SMOTE/precision_recall_f1/SMOTE_perform(S).csv',index=False, header=False)

    # confusion matrix 저장
    Confusion_Result = np.array(Confusion_Result)
    Confusion_Result = Confusion_Result.reshape((-1, 7))
    df_2 = pd.DataFrame(Confusion_Result)
    df_2.to_csv('C:/Users/com/Desktop/pytorch/save_performance/Border_SMOTE/confusion/SMOTE_confusion_matrix(S).csv',
                index=False, header=False)

    total_test_time = time.time() - total_start_time
    print('총 실험 소요된 시간 ... : {:.2f}'.format(total_test_time))

    return Perform_Result, Confusion_Result


'S action --------------------------------------------------------------------------------------------------------------'

Major_x,Major_y=load.ONE_sample_Read('D:/Data/signal_data/array/normalization/10240')

Major_x = Major_x[:4800]
Major_y = Major_y[:4800]


# minor 로드 / sample 갯수 10240 - (4850/3000), 5120 - (9700/6000), 2560 -(19400/12000)
S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y=load.ONE_mi_sample_Read('D:/Data/signal_data/csv/normalization/10240',1,48,48*2,10240,42) #97,3

# 클래스별로 SMOTE
# All_x, All_y, Test_x, Test_y = Cnn.One_all_data_split(Major_x, Major_y, S_Minor_x, S_Minor_y, W_Minor_x, W_Minor_y,7, 7, 1)
# Train_x, Train_y = Separate_Minor(6)

# Knn_minor_sum, Danger_index = Byclass_borderline_SMOTE(Train_x,Train_y,6,5)

Border_SMOTE_perform_S,Border_SMOTE_confusion_S = Border_S(Major_x,Major_y,S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y,device,20,5)


'M action --------------------------------------------------------------------------------------------------------------'

Major_x,Major_y=load.ONE_sample_Read('D:/Data/signal_data/array/normalization/10240')

Major_x = Major_x[:4800]
Major_y = Major_y[:4800]

# minor 로드 / sample 갯수 10240 - (4850/3000), 5120 - (9700/6000), 2560 -(19400/12000)
S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y=load.ONE_mi_sample_Read('D:/Data/signal_data/csv/normalization/10240',1,64,64*2,10240,42) #97,3

# 클래스별로 SMOTE
# All_x, All_y, Test_x, Test_y = Cnn.One_all_data_split(Major_x, Major_y, S_Minor_x, S_Minor_y, W_Minor_x, W_Minor_y,7, 7, 1)
# Train_x, Train_y = Separate_Minor(6)

# Knn_minor_sum, Danger_index = Byclass_borderline_SMOTE(Train_x,Train_y,6,5)


Border_SMOTE_perform_M,Border_SMOTE_confusion_M = Border_M(Major_x,Major_y,S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y,device,20,5)


'W action --------------------------------------------------------------------------------------------------------------'

Major_x,Major_y=load.ONE_sample_Read('D:/Data/signal_data/array/normalization/10240')

Major_x = Major_x[:4800]
Major_y = Major_y[:4800]

# minor 로드 / sample 갯수 10240 - (4850/3000), 5120 - (9700/6000), 2560 -(19400/12000)
S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y=load.ONE_mi_sample_Read('D:/Data/signal_data/csv/normalization/10240',1,96,96*2,10240,42) #97,3

# 클래스별로 SMOTE
# All_x, All_y, Test_x, Test_y = Cnn.One_all_data_split(Major_x, Major_y, S_Minor_x, S_Minor_y, W_Minor_x, W_Minor_y,7, 7, 1)
# Train_x, Train_y = Separate_Minor(6)

# Knn_minor_sum, Danger_index = Byclass_borderline_SMOTE(Train_x,Train_y,6,5)


Border_SMOTE_perform_W,Border_SMOTE_confusion_W = Border_W(Major_x,Major_y,S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y,device,20,5)


