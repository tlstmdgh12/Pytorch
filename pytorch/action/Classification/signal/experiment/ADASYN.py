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

'============================================================================'
'======== SMOTE 계열들은 Structure, setting, exper 구분하지 않고 한번에 진행 ======'
'========              실험 1회 소요시간 : ??분       ==========================='
'============================================================================'



def ADASYN_oversampling(Train_x, minor_index, knn_minor_ratio_normal_int, k, cl):
    # fitting the model
    knn = NearestNeighbors(n_neighbors=k+1, n_jobs=1)
    knn.fit(Train_x)
    k_dist, k_ind = knn.kneighbors(Train_x)

    minor_k_ind = k_ind[minor_index] # (minor 데이터 + minor 데이터의 이웃들)

    base_indice = minor_k_ind[:,0]  # minor 데이터만 따로 분리

    sum_samples = np.empty((0,10240)) # sample을 추가시킬 빈 array 생성

    for i in range(len(minor_k_ind)):

        # base_indices = np.random.choice(base_indice,knn_minor_ratio_normal_int[0])
        base_indices = np.repeat(base_indice[i],knn_minor_ratio_normal_int[i])

        neighbor_indices = np.random.choice(list(range(1, k+1)), knn_minor_ratio_normal_int[i])

        X_base = Train_x[base_indices]

        neighbor_index = k_ind[base_indices, neighbor_indices]
        # X_neighbor = Train_x[k_ind[base_indices, neighbor_indices]]
        X_neighbor = Train_x[neighbor_index]

        samples = X_base + np.multiply(np.random.rand(knn_minor_ratio_normal_int[i], 1),
                    X_neighbor - X_base)

        sum_samples = np.append(sum_samples, samples, axis=0)

    return sum_samples, [cl]* len(sum_samples)

def S_ADASYN(Major_x,Major_y,S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y,device,exper_epoch,k):
    total_start_time = time.time()

    Perform_Result = []
    Confusion_Result = []

    for ex_idx in range(exper_epoch):
        print(ex_idx + 1, "번째 S_ADASYN 현재 실험 진행중입니다 ==============================================================")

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

        ## ADASYN 계산용 -----------------------------------------------------------
        for i in range(1, len(labels)):

            # minor 클래스만 따로 분리하기 위해서 인덱스를 구함
            minor_index = np.where(Train_y ==i)[0]

            # 모든 클래스에 대해서 이웃 계산
            nn = NearestNeighbors(n_neighbors=k + 1, n_jobs=1)
            nn.fit(Train_x)
            dist, ind = nn.kneighbors(Train_x)  # 모든 클래스에 대한 이웃
            ind = ind[:, 1:]
            knn_ind = ind[minor_index]  # 모든 데이터의 이웃 중 minor 클래스의 이웃만 따로 분리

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

            knn_minor = np.array(knn_minor_list)  # 이웃이 minor면 1 아니면 0
            knn_minor = knn_minor.reshape(-1, k)
            knn_minor_sum = knn_minor.sum(axis=1)  # 이웃이 minority인 갯수

            knn_minor_ratio = knn_minor_sum / k

            if np.sum(knn_minor_ratio)>0:
                knn_minor_ratio_normal = knn_minor_ratio/(np.sum(knn_minor_ratio))

                G = len(Train_x)-label_num[k]  #G = 다수 클래스 갯수 - 소수 클래스 갯수

                knn_minor_ratio_normal_int = np.round((G *knn_minor_ratio_normal),0).astype(int)

                xsamp, ysamp = ADASYN_oversampling(Train_x, minor_index, knn_minor_ratio_normal_int, k, i)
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
    df_1.to_csv('C:/Users/com/Desktop/pytorch/save_performance/ADASYN/precision_recall_f1/ADASYN_perform(S)_ex.csv',index=False, header=False)

    # confusion matrix 저장
    Confusion_Result = np.array(Confusion_Result)
    Confusion_Result = Confusion_Result.reshape((-1, 7))
    df_2 = pd.DataFrame(Confusion_Result)
    df_2.to_csv('C:/Users/com/Desktop/pytorch/save_performance/ADASYN/confusion/ADASYN_confusion_matrix(S)_ex.csv',
                index=False, header=False)

    total_test_time = time.time() - total_start_time
    print('총 실험 소요된 시간 ... : {:.2f}'.format(total_test_time))

    return Perform_Result, Confusion_Result

def M_ADASYN(Major_x,Major_y,S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y,device,exper_epoch,k):
    total_start_time = time.time()

    Perform_Result = []
    Confusion_Result = []

    for ex_idx in range(exper_epoch):
        print(ex_idx + 1, "번째 M_ADASYN 현재 실험 진행중입니다 ==============================================================")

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

        ## ADASYN 계산용 -----------------------------------------------------------
        for i in range(1, len(labels)):

            # minor 클래스만 따로 분리하기 위해서 인덱스를 구함
            minor_index = np.where(Train_y ==i)[0]

            # 모든 클래스에 대해서 이웃 계산
            nn = NearestNeighbors(n_neighbors=k + 1, n_jobs=1)
            nn.fit(Train_x)
            dist, ind = nn.kneighbors(Train_x)  # 모든 클래스에 대한 이웃
            ind = ind[:, 1:]
            knn_ind = ind[minor_index]  # 모든 데이터의 이웃 중 minor 클래스의 이웃만 따로 분리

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

            knn_minor = np.array(knn_minor_list)  # 이웃이 minor면 1 아니면 0
            knn_minor = knn_minor.reshape(-1, k)
            knn_minor_sum = knn_minor.sum(axis=1)  # 이웃이 minority인 갯수

            knn_minor_ratio = knn_minor_sum / k

            if np.sum(knn_minor_ratio)>0:
                knn_minor_ratio_normal = knn_minor_ratio/(np.sum(knn_minor_ratio))

                G = len(Train_x)-label_num[k] #G = 다수 클래스 갯수 - 소수 클래스 갯수

                knn_minor_ratio_normal_int = np.round((G *knn_minor_ratio_normal),0).astype(int)

                xsamp, ysamp = ADASYN_oversampling(Train_x, minor_index,knn_minor_ratio_normal_int, k, i)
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
    df_1.to_csv('C:/Users/com/Desktop/pytorch/save_performance/ADASYN/precision_recall_f1/ADASYN_perform(M).csv',index=False, header=False)

    # confusion matrix 저장
    Confusion_Result = np.array(Confusion_Result)
    Confusion_Result = Confusion_Result.reshape((-1, 7))
    df_2 = pd.DataFrame(Confusion_Result)
    df_2.to_csv('C:/Users/com/Desktop/pytorch/save_performance/ADASYN/confusion/ADASYN_confusion_matrix(M).csv',
                index=False, header=False)

    total_test_time = time.time() - total_start_time
    print('총 실험 소요된 시간 ... : {:.2f}'.format(total_test_time))

    return Perform_Result, Confusion_Result

def W_ADASYN(Major_x,Major_y,S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y,device,exper_epoch,k):
    total_start_time = time.time()

    Perform_Result = []
    Confusion_Result = []

    for ex_idx in range(exper_epoch):
        print(ex_idx + 1, "번째 W_ADASYN 현재 실험 진행중입니다 ==============================================================")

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

        ## ADASYN 계산용 -----------------------------------------------------------
        for i in range(1, len(labels)):

            # minor 클래스만 따로 분리하기 위해서 인덱스를 구함
            minor_index = np.where(Train_y ==i)[0]

            # 모든 클래스에 대해서 이웃 계산
            nn = NearestNeighbors(n_neighbors=k + 1, n_jobs=1)
            nn.fit(Train_x)
            dist, ind = nn.kneighbors(Train_x)  # 모든 클래스에 대한 이웃
            ind = ind[:, 1:]
            knn_ind = ind[minor_index]  # 모든 데이터의 이웃 중 minor 클래스의 이웃만 따로 분리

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

            knn_minor = np.array(knn_minor_list)  # 이웃이 minor면 1 아니면 0
            knn_minor = knn_minor.reshape(-1, k)
            knn_minor_sum = knn_minor.sum(axis=1)  # 이웃이 minority인 갯수

            knn_minor_ratio = knn_minor_sum / k

            if np.sum(knn_minor_ratio) > 0 :
                knn_minor_ratio_normal = knn_minor_ratio/(np.sum(knn_minor_ratio))

                G = len(Train_x)-label_num[k] #G = 다수 클래스 갯수 - 소수 클래스 갯수

                knn_minor_ratio_normal_int = np.round((G *knn_minor_ratio_normal),0).astype(int)

                xsamp, ysamp = ADASYN_oversampling(Train_x, minor_index,knn_minor_ratio_normal_int, k, i)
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
    df_1.to_csv('C:/Users/com/Desktop/pytorch/save_performance/ADASYN/precision_recall_f1/ADASYN_perform(W).csv',index=False, header=False)

    # confusion matrix 저장
    Confusion_Result = np.array(Confusion_Result)
    Confusion_Result = Confusion_Result.reshape((-1, 7))
    df_2 = pd.DataFrame(Confusion_Result)
    df_2.to_csv('C:/Users/com/Desktop/pytorch/save_performance/ADASYN/confusion/ADASYN_confusion_matrix(W).csv',
                index=False, header=False)

    total_test_time = time.time() - total_start_time
    print('총 실험 소요된 시간 ... : {:.2f}'.format(total_test_time))

    return Perform_Result, Confusion_Result



def Debug_S_ADASYN(Major_x,Major_y,S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y,device,exper_epoch,k):
    total_start_time = time.time()

    Perform_Result = []
    Confusion_Result = []

    for ex_idx in range(exper_epoch):
        print(ex_idx + 1, "번째 S_ADASYN 현재 Debug 실험 진행중입니다 ==============================================================")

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

        ## ADASYN 계산용 -----------------------------------------------------------
        for i in range(1, len(labels)):
            if i == 6:
                # minor 클래스만 따로 분리하기 위해서 인덱스를 구함
                minor_index = np.where(Train_y ==i)[0]

                # 모든 클래스에 대해서 이웃 계산
                nn = NearestNeighbors(n_neighbors=k + 1, n_jobs=1)
                nn.fit(Train_x)
                dist, ind = nn.kneighbors(Train_x)  # 모든 클래스에 대한 이웃
                ind = ind[:, 1:]
                knn_ind = ind[minor_index]  # 모든 데이터의 이웃 중 minor 클래스의 이웃만 따로 분리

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

                knn_minor = np.array(knn_minor_list)  # 이웃이 minor면 1 아니면 0
                knn_minor = knn_minor.reshape(-1, k)
                knn_minor_sum = knn_minor.sum(axis=1)  # 이웃이 minority인 갯수

                knn_minor_ratio = knn_minor_sum / k

                if np.sum(knn_minor_ratio)>0:
                    knn_minor_ratio_normal = knn_minor_ratio/(np.sum(knn_minor_ratio))

                    G = len(Train_x)-label_num[k]  #G = 다수 클래스 갯수 - 소수 클래스 갯수

                    knn_minor_ratio_normal_int = np.round((G *knn_minor_ratio_normal),0).astype(int)

                    xsamp, ysamp = ADASYN_oversampling(Train_x, minor_index, knn_minor_ratio_normal_int, k, i)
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
    df_1.to_csv('C:/Users/com/Desktop/pytorch/save_performance/ADASYN/precision_recall_f1/ADASYN_perform(S)_ex.csv',index=False, header=False)

    # confusion matrix 저장
    Confusion_Result = np.array(Confusion_Result)
    Confusion_Result = Confusion_Result.reshape((-1, 7))
    df_2 = pd.DataFrame(Confusion_Result)
    df_2.to_csv('C:/Users/com/Desktop/pytorch/save_performance/ADASYN/confusion/ADASYN_confusion_matrix(S)_ex.csv',
                index=False, header=False)

    total_test_time = time.time() - total_start_time
    print('총 실험 소요된 시간 ... : {:.2f}'.format(total_test_time))

    return Perform_Result, Confusion_Result

def ex_S_ADASYN(Major_x,Major_y,S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y,device,exper_epoch,k):
    total_start_time = time.time()

    Perform_Result = []
    Confusion_Result = []

    for ex_idx in range(exper_epoch):
        print(ex_idx + 1, "번째 S_ADASYN 현재 실험 진행중입니다 ==============================================================")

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

        ## ADASYN 계산용 -----------------------------------------------------------
        for i in range(1, len(labels)):

            # minor 클래스만 따로 분리하기 위해서 인덱스를 구함
            minor_index = np.where(Train_y ==i)[0]

            # 모든 클래스에 대해서 이웃 계산
            nn = NearestNeighbors(n_neighbors=k + 1, n_jobs=1)
            nn.fit(Train_x)
            dist, ind = nn.kneighbors(Train_x)  # 모든 클래스에 대한 이웃
            ind = ind[:, 1:]
            knn_ind = ind[minor_index]  # 모든 데이터의 이웃 중 minor 클래스의 이웃만 따로 분리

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

            knn_minor = np.array(knn_minor_list)  # 이웃이 minor면 1 아니면 0
            knn_minor = knn_minor.reshape(-1, k)
            knn_minor_sum = knn_minor.sum(axis=1)  # 이웃이 minority인 갯수

            knn_minor_ratio = knn_minor_sum / k

            if np.sum(knn_minor_ratio)> 0 :
                knn_minor_ratio_normal = knn_minor_ratio/(np.sum(knn_minor_ratio))

                G = len(Train_x)-label_num[k] #G = 다수 클래스 갯수 - 소수 클래스 갯수

                knn_minor_ratio_normal_int = np.round((G *knn_minor_ratio_normal),0).astype(int)

                xsamp, ysamp = ADASYN_oversampling(Train_x, minor_index, knn_minor_ratio_normal_int, k, i)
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
    df_1.to_csv('C:/Users/com/Desktop/pytorch/save_performance/ADASYN/precision_recall_f1/ADASYN_perform(S).csv',index=False, header=False)

    # confusion matrix 저장
    Confusion_Result = np.array(Confusion_Result)
    Confusion_Result = Confusion_Result.reshape((-1, 7))
    df_2 = pd.DataFrame(Confusion_Result)
    df_2.to_csv('C:/Users/com/Desktop/pytorch/save_performance/ADASYN/confusion/ADASYN_confusion_matrix(S).csv',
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

ADASYN_perform_S, ADASYN_confusion_S = S_ADASYN(Major_x,Major_y,S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y,device,20,5)


'M action --------------------------------------------------------------------------------------------------------------'

Major_x,Major_y=load.ONE_sample_Read('D:/Data/signal_data/array/normalization/10240')

Major_x = Major_x[:4800]
Major_y = Major_y[:4800]

# minor 로드 / sample 갯수 10240 - (4850/3000), 5120 - (9700/6000), 2560 -(19400/12000)
S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y=load.ONE_mi_sample_Read('D:/Data/signal_data/csv/normalization/10240',1,64,64*2,10240,42) #97,3

ADASYN_perform_M, ADASYN_confusion_M = M_ADASYN(Major_x,Major_y,S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y,device,20,5)


'W action --------------------------------------------------------------------------------------------------------------'

Major_x,Major_y=load.ONE_sample_Read('D:/Data/signal_data/array/normalization/10240')

Major_x = Major_x[:4800]
Major_y = Major_y[:4800]

# minor 로드 / sample 갯수 10240 - (4850/3000), 5120 - (9700/6000), 2560 -(19400/12000)
S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y=load.ONE_mi_sample_Read('D:/Data/signal_data/csv/normalization/10240',1,96,96*2,10240,42) #97,3

ADASYN_perform_W, ADASYN_confusion_W = W_ADASYN(Major_x,Major_y,S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y,device,20,5)


'S_Debug action --------------------------------------------------------------------------------------------------------------'

Major_x,Major_y=load.ONE_sample_Read('D:/Data/signal_data/array/normalization/10240')

Major_x = Major_x[:4800]
Major_y = Major_y[:4800]


# minor 로드 / sample 갯수 10240 - (4850/3000), 5120 - (9700/6000), 2560 -(19400/12000)
S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y=load.ONE_mi_sample_Read('D:/Data/signal_data/csv/normalization/10240',1,48,48*2,10240,42) #97,3

# 클래스별로 SMOTE
# All_x, All_y, Test_x, Test_y = Cnn.One_all_data_split(Major_x, Major_y, S_Minor_x, S_Minor_y, W_Minor_x, W_Minor_y,7, 7, 1)
# Train_x, Train_y = Separate_Minor(6)

# Knn_minor_sum, Danger_index = Byclass_borderline_SMOTE(Train_x,Train_y,6,5)

ADASYN_perform_S, ADASYN_confusion_S = Debug_S_ADASYN(Major_x,Major_y,S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y,device,20,5)


# sum_list = []
#
# for i in range(len(knn_minor)):
#     if knn_minor[i] > 0 :
#         sum_list.append(1)
#     else:
#         sum_list.append(0)
#
# sum_ = sum(sum_list)
#
