import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import numpy as np
import os
import pandas as pd
import time
import os.path
import glob
from torch.utils.data import DataLoader
from torchvision.utils import make_grid
import random
from sklearn.preprocessing import LabelEncoder,MinMaxScaler,OneHotEncoder,MaxAbsScaler

# 폴더 안의 데이터 로드
def Folder_data_Read(data_path,sample_size,seed):

    path_1 = data_path + '/*'  # 파일 경로 설정-> 폴더 안의 파일을 가져오기 위해서 '/*' 추가

    file_list = glob.glob(path_1) # glob모듈의 glob은 제시한 조건에 맞는 파일명을 리스트 형식으로 반환

    start_time = time.time()

    data = []

    for i in range(sample_size):

        file_random = []
        random.seed(seed)
        ex = random.randint(1, len(file_list[i]) - 1)  # 폴더 안의 파일을 랜덤으로 추출 / list는 0부터 세기 때문에 -1해야됨
        while ex in file_random:
            ex = random.randint(1, len(file_list[i]) - 1)  # ex : 1~ (폴더 안의 파일 갯수)의 정수 값을 랜덤으로 가짐
        file_random.append(ex)

        if file_list[ex].endswith('.csv'):  # 해당 폴더의 확장자가 csv일 경우에만 불러오기, endswith()=끝부분 조건

            # 해당 폴더의 모든 csv 파일을 data에 저장
            df = pd.read_csv(file_list[ex], header=None)
            # vibration & acoustic data만을 가져옴
            # df_1 = df.iloc[1:, 1:]     # [256,256]만큼만 가져오기

            # data.append(df_1)
            data.append(df)
            test_time = time.time() - start_time
            print("현재 불러오는 Dataset ... ", str(i + 1), '번째')
            print("소요된 시간 .... , {:.3f}" .format(test_time))

    return data

# 하나의 폴더 안의 데이터 전부 로드 & 클래스 부여 -> 클래스 인덱스 설정 필요
def Folder_class(data_path,file_sample_size,cl_index):
    path_1 = data_path + '/*'  # 파일 경로 설정-> 폴더 안의 파일을 가져오기 위해서 '/*' 추가

    file_list = glob.glob(path_1) # glob모듈의 glob은 제시한 조건에 맞는 파일명을 리스트 형식으로 반환

    start_time = time.time()

    data = []

    for i in range(1):

        file_random = []

        ex = random.randint(1, len(file_list[i]) - 1)  # 폴더 안의 파일을 랜덤으로 추출 / list는 0부터 세기 때문에 -1해야됨
        while ex in file_random:
            ex = random.randint(1, len(file_list[i]) - 1)  # ex : 1~ (폴더 안의 파일 갯수)의 정수 값을 랜덤으로 가짐
        file_random.append(ex)

        if file_list[ex].endswith('.csv'):  # 해당 폴더의 확장자가 csv일 경우에만 불러오기, endswith()=끝부분 조건

            # 해당 폴더의 모든 csv 파일을 data에 저장
            df = pd.read_csv(file_list[ex], header=None)
            # vibration & acoustic data만을 가져옴
            df_1 = df.iloc[1:, 1:]     # [256,256]만큼만 가져오기

            folder = os.listdir('D:/spec_1sec/128/spec_vibration')[cl_index]

            Class = []

            for s in range(len(df_1)):
                Class.append(folder)

            df_1['class'] = Class

            data.append(df_1)

            test_time = time.time() - start_time
            print("현재 불러오는 Dataset ... ", str(i + 1), '번째')
            print("소요된 시간 .... , {:.3f}" .format(test_time))

    return data

# 정상과 이상 데이터 로드 갯수 다르게
def Imbal_data_Read(data_path,major_size,minor_size):
#    os.chdir('D:/spec_1sec')  # 경로를 입력하세요
    os.chdir(data_path)

#    path = 'D:/spec_1sec\*'  # 상위 폴더 경로 설정
    path = data_path+'\*'
    folder_list = glob.glob(path)  # 폴더 리스트 설정

    file = []

    for i in range(len(folder_list)):
        file_path = folder_list[i] + '\*'
        file.append(glob.glob(file_path))  # file에 각 폴더 별 csv파일 불러오기

    start_time = time.time()

    data = []

    for i in range(len(file)):
        if i ==0:

            file_random=[]

            for j in range(major_size):
                ex = random.randint(1, len(file[i])-1)   #폴더 안의 파일을 랜덤으로 추출 / list는 0부터 세기 때문에 -1해야됨
                while ex in file_random:
                    ex = random.randint(1, len(file[i])-1) # ex : 1~ (폴더 안의 파일 갯수)의 정수 값을 랜덤으로 가짐
                file_random.append(ex)

                if file[i][ex].endswith('.csv'):
                    df = pd.read_csv(file[i][ex], header=None)
                    df_1 = df.iloc[1:, 1:]

                    data.append(df_1)

                    test_time = time.time() - start_time
                    print("현재 불러오는 Dataset ... ", str(i+1), '번째 파일', str(j+1), "Dataset ...")
                #    print("Testing Time .... ", test_time)
                    print('총 소요된 시간 ... : {:.2f}'.format(test_time))
        else:
            for k in range(minor_size):
                ex = random.randint(1, len(file[i]) - 1)  # 폴더 안의 파일을 랜덤으로 추출 / list는 0부터 세기 때문에 -1해야됨
                while ex in file_random:
                    ex = random.randint(1, len(file[i]) - 1)  # ex : 1~ (폴더 안의 파일 갯수)의 정수 값을 랜덤으로 가짐
                file_random.append(ex)

                if file[i][ex].endswith('.csv'):
                    df = pd.read_csv(file[i][ex], header=None)
                    df_1 = df.iloc[1:, 1:]
                    data.append(df_1)

                    test_time = time.time() - start_time
                    print("현재 불러오는 Dataset ... ", str(i + 1), '번째 파일', str(k + 1), "Dataset ...")
                    #    print("Testing Time .... ", test_time)
                    print('총 소요된 시간 ... : {:.2f}'.format(test_time))

    return data

# 정규화까지 진행
def Imbal_class_Read(data_path, major_size, minor_size):
    scaler = MinMaxScaler()  # 0~1 정규화
    le = LabelEncoder()

    os.chdir(data_path)      # 경로를 입력하세요

    path = data_path + '\*'         # 상위 폴더 경로 설정
    folder_list = glob.glob(path)   # 폴더 리스트 설정

    file = []

    for i in range(len(folder_list)):
        file_path = folder_list[i] + '\*'
        file.append(glob.glob(file_path))  # file에 각 폴더 별 csv파일 불러오기

    start_time = time.time()

    major_len = []
    minor_len = []
    data = []

    for i in range(len(file)):
        if i == 0:

            file_random = []
            y = []

            for j in range(major_size):
                ex = random.randint(0, len(file[i]) - 1)  # 폴더 안의 파일을 랜덤으로 추출 / list는 0부터 세기 때문에 -1해야됨
                while ex in file_random:
                    ex = random.randint(0, len(file[i]) - 1)  # ex : 1~ (폴더 안의 파일 갯수)의 정수 값을 랜덤으로 가짐
                file_random.append(ex)

                if file[i][ex].endswith('.csv'):
                    df = pd.read_csv(file[i][ex], header=None)
                    df_1 = df.iloc[1:, 1:]

                    folder = os.listdir(data_path)[i]

                    y.append(folder)

                    data.append(df_1)
                    major_len.append(df_1)

                    test_time = time.time() - start_time
                    print("현재 불러오는 Dataset ... ", str(i + 1), '번째 파일', str(j + 1), "Dataset ...")
                    #    print("Testing Time .... ", test_time)
                    print('총 소요된 시간 ... : {:.2f}'.format(test_time))

        else:
            file_random = []

            for k in range(minor_size):
                ex = random.randint(0, len(file[i]) - 1)  # 폴더 안의 파일을 랜덤으로 추출 / list는 0부터 세기 때문에 -1해야됨
                while ex in file_random:
                    ex = random.randint(0, len(file[i]) - 1)  # ex : 1~ (폴더 안의 파일 갯수)의 정수 값을 랜덤으로 가짐
                file_random.append(ex)

                if file[i][ex].endswith('.csv'):
                    df = pd.read_csv(file[i][ex], header=None)
                    df_1 = df.iloc[1:, 1:]

                    folder = os.listdir(data_path)[i]

                    y.append(folder)

                    data.append(df_1)
                    minor_len.append(df_1)

                    test_time = time.time() - start_time
                    print("현재 불러오는 Dataset ... ", str(i + 1), '번째 파일', str(k + 1), "Dataset ...")
                    #    print("Testing Time .... ", test_time)
                    print('총 소요된 시간 ... : {:.2f}'.format(test_time))

    data = np.array(data)
    y = np.array(y)

    x = data[:, :, :].astype('float32')

    # for i in range(len(x)):
    #     x[i] = scaler.fit_transform(x[i])

    y = le.fit_transform(y)

    major_x = x[:len(major_len)]
    minor_x = x[len(major_len):]

    major_y = y[:len(major_len)]
    major_y = major_y.reshape(-1,1)

    minor_y = y[len(major_len):]
    minor_y = minor_y.reshape(-1, 1)

    return major_x,major_y, minor_x,minor_y

# vibration,acoustic에서 각각 load, data_path1->major
def Each_folder_Read(data_path1,data_path2, major_size, minor_size):
    scaler = MinMaxScaler()  # 0~1 정규화
    le = LabelEncoder()

    #1번째 경로
    os.chdir(data_path1)      # 경로를 입력하세요

    path1 = data_path1 + '\*'         # 상위 폴더 경로 설정
    folder_list1 = glob.glob(path1)   # 폴더 리스트 설정

    file1 = []

    for i in range(len(folder_list1)):
        file_path1 = folder_list1[i] + '\*'
        file1.append(glob.glob(file_path1))  # file에 각 폴더 별 csv파일 불러오기

    #2번째 경로
    os.chdir(data_path2)  # 경로를 입력하세요

    path2 = data_path2 + '\*'  # 상위 폴더 경로 설정
    folder_list2 = glob.glob(path2)  # 폴더 리스트 설정

    file2 = []

    for i in range(len(folder_list2)):
        file_path2 = folder_list2[i] + '\*'
        file2.append(glob.glob(file_path2))  # file에 각 폴더 별 csv파일 불러오기

    start_time = time.time()

    major_len = []
    minor_len = []
    data = []

    for i in range(len(file1)):
        if i == 0:

            file_random = []
            y = []

            for j in range(major_size):
                ex = random.randint(0, len(file1[i]) - 1)  # 폴더 안의 파일을 랜덤으로 추출 / list는 0부터 세기 때문에 -1해야됨
                while ex in file_random:
                    ex = random.randint(0, len(file1[i]) - 1)  # ex : 1~ (폴더 안의 파일 갯수)의 정수 값을 랜덤으로 가짐
                file_random.append(ex)

                if file1[i][ex].endswith('.csv'):
                    df = pd.read_csv(file1[i][ex], header=None)
                    df_1 = df.iloc[1:, 1:]

                    folder1 = os.listdir(data_path1)[i]

                    y.append(folder1)

                    data.append(df_1)
                    major_len.append(df_1)

                    test_time = time.time() - start_time
                    print("현재 불러오는 Dataset ... ", str(i + 1), '번째 파일', str(j + 1), "Dataset ...")
                    #    print("Testing Time .... ", test_time)
                    print('총 소요된 시간 ... : {:.2f}'.format(test_time))

        else:
            file_random = []

            for k in range(minor_size):
                ex = random.randint(0, len(file2[i]) - 1)  # 폴더 안의 파일을 랜덤으로 추출 / list는 0부터 세기 때문에 -1해야됨
                while ex in file_random:
                    ex = random.randint(0, len(file2[i]) - 1)  # ex : 1~ (폴더 안의 파일 갯수)의 정수 값을 랜덤으로 가짐
                file_random.append(ex)

                if file2[i][ex].endswith('.csv'):
                    df_2 = pd.read_csv(file2[i][ex], header=None)
                    df_3 = df_2.iloc[1:, 1:]

                    folder2 = os.listdir(data_path2)[i]

                    y.append(folder2)

                    data.append(df_3)
                    minor_len.append(df_3)

                    test_time = time.time() - start_time
                    print("현재 불러오는 Dataset ... ", str(i + 1), '번째 파일', str(k + 1), "Dataset ...")
                    #    print("Testing Time .... ", test_time)
                    print('총 소요된 시간 ... : {:.2f}'.format(test_time))

    data = np.array(data)
    y = np.array(y)

    x = data[:, :, :].astype('float32')

    # for i in range(len(x)):
    #     x[i] = scaler.fit_transform(x[i])

    y = le.fit_transform(y)

    major_x = x[:len(major_len)]
    minor_x = x[len(major_len):]

    major_y = y[:len(major_len)]
    major_y = major_y.reshape(-1,1)

    minor_y = y[len(major_len):]
    minor_y = minor_y.reshape(-1, 1)

    return major_x,major_y, minor_x,minor_y

#1D_CNN용 - 50초짜리 csv load
def ONE_Imbal_Origin_Read(data_path, major_size, minor_size):
    scaler = MinMaxScaler()  # 0~1 정규화
    le = LabelEncoder()

    os.chdir(data_path)
    # os.chdir('D:/bearing/bearing_data')

    path = data_path + '\*'  # 상위 폴더 경로 설정
    # path = 'D:/bearing/bearing_data' + '\*'

    folder_list = glob.glob(path)  # 폴더 리스트 설정

    file = []

    for i in range(len(folder_list)):
        file_path = folder_list[i] + '\*'
        file.append(glob.glob(file_path))  # file에 각 폴더 별 csv파일 불러오기

    start_time = time.time()

    major_len = []
    minor_len = []
    data = []

    for i in range(len(file)):
        if i == 0:

            file_random = []
            y = []

            for j in range(major_size):
                ex = random.randint(0, len(file[i]) - 1)  # 폴더 안의 파일을 랜덤으로 추출 / list는 0부터 세기 때문에 -1해야됨
                while ex in file_random:
                    ex = random.randint(0, len(file[i]) - 1)  # ex : 1~ (폴더 안의 파일 갯수)의 정수 값을 랜덤으로 가짐
                file_random.append(ex)

                if file[i][ex].endswith('.csv'):
                    df = pd.read_csv(file[i][ex], encoding='cp949', header=None, low_memory=False)
                    df_1 = df.iloc[1:, 1:2]

                    folder = os.listdir(data_path)[i]

                    y.append(folder)

                    data.append(df_1)
                    major_len.append(df_1)

                    test_time = time.time() - start_time
                    print("현재 불러오는 Dataset ... ", str(i + 1), '번째 파일', str(j + 1), "Dataset ...")
                    #    print("Testing Time .... ", test_time)
                    print('총 소요된 시간 ... : {:.2f}'.format(test_time))

        else:
            file_random = []

            for k in range(minor_size):
                ex = random.randint(0, len(file[i]) - 1)  # 폴더 안의 파일을 랜덤으로 추출 / list는 0부터 세기 때문에 -1해야됨
                while ex in file_random:
                    ex = random.randint(0, len(file[i]) - 1)  # ex : 1~ (폴더 안의 파일 갯수)의 정수 값을 랜덤으로 가짐
                file_random.append(ex)

                if file[i][ex].endswith('.csv'):
                    df = pd.read_csv(file[i][ex], encoding='cp949', header=None, low_memory=False)
                    df_1 = df.iloc[1:, 1:2]

                    folder = os.listdir(data_path)[i]

                    y.append(folder)

                    data.append(df_1)
                    minor_len.append(df_1)

                    test_time = time.time() - start_time
                    print("현재 불러오는 Dataset ... ", str(i + 1), '번째 파일', str(k + 1), "Dataset ...")
                    #    print("Testing Time .... ", test_time)
                    print('총 소요된 시간 ... : {:.2f}'.format(test_time))

    data = np.array(data)
    data = data.reshape(-1, 10240)
    y = np.array(y)

    x = data[:, :].astype('float32')

    ##########정규화 여부 결정 ################################
    # x = x.reshape(len(x), -1, 1)
    #
    # for i in range(len(x)):
    #     x[i] = scaler.fit_transform(x[i])
    #
    # x = x.reshape(len(x),-1)
    ############################################################

    y = le.fit_transform(y)

    major_x = x[:len(major_len)]
    minor_x = x[len(major_len):]

    major_y = y[:len(major_len)]
    major_y = major_y.reshape(-1)

    minor_y = y[len(major_len):]
    minor_y = minor_y.reshape(-1)

    return major_x,major_y,minor_x,minor_y

#1D_CNN용 - sample_len별로 load
def ONE_all_sample_Read(data_path, major_size,s_minor_size, w_minor_size,sample_len,seed):
    scaler = MinMaxScaler()  # 0~1 정규화
    le = LabelEncoder()

    os.chdir(data_path)
    # os.chdir('D:/Data/signal_data/csv/normalization/10240')

    path = data_path + '\*'  # 상위 폴더 경로 설정
    # path = 'D:/Data/signal_data/csv/normalization/10240' + '\*'

    folder_list = glob.glob(path)  # 폴더 리스트 설정

    file = []

    for i in range(len(folder_list)):
        file_path = folder_list[i] + '\*'
        file.append(glob.glob(file_path))  # file에 각 폴더 별 csv파일 불러오기

    start_time = time.time()

    major_len = []
    s_minor_len = []
    w_minor_len = []
    data = []

    for i in range(len(file)):
        if i == 0:

            file_random = []
            y = []

            for j in range(major_size):
                random.seed(seed)
                ex = random.randint(0, len(file[i]) - 1)  # 폴더 안의 파일을 랜덤으로 추출 / list는 0부터 세기 때문에 -1해야됨
                while ex in file_random:
                    ex = random.randint(0, len(file[i]) - 1)  # ex : 1~ (폴더 안의 파일 갯수)의 정수 값을 랜덤으로 가짐
                file_random.append(ex)

                if file[i][ex].endswith('.csv'):
                    df = pd.read_csv(file[i][ex], encoding='cp949', header=None, low_memory=False)
                    # df_1 = df.iloc[1:, 1:2]

                    folder = os.listdir(data_path)[i]

                    y.append(folder)

                    data.append(df)
                    major_len.append(df)

                    test_time = time.time() - start_time
                    if j%100 == 0:
                        print("현재 불러오는 Dataset ... ", str(i + 1), '번째 파일', str(j + 1), "Dataset ...")
                        #    print("Testing Time .... ", test_time)
                        print('총 소요된 시간 ... : {:.2f}'.format(test_time))

        elif 1<=i<=3:
            file_random = []

            for k in range(s_minor_size):
                random.seed(seed)
                ex = random.randint(0, len(file[i]) - 1)  # 폴더 안의 파일을 랜덤으로 추출 / list는 0부터 세기 때문에 -1해야됨
                while ex in file_random:
                    ex = random.randint(0, len(file[i]) - 1)  # ex : 1~ (폴더 안의 파일 갯수)의 정수 값을 랜덤으로 가짐
                file_random.append(ex)

                if file[i][ex].endswith('.csv'):
                    df = pd.read_csv(file[i][ex], encoding='cp949', header=None, low_memory=False)
                    # df_1 = df.iloc[1:, 1:2]

                    folder = os.listdir(data_path)[i]

                    y.append(folder)

                    data.append(df)
                    s_minor_len.append(df)

                    test_time = time.time() - start_time

                    if k % 10 == 0:
                        print("현재 불러오는 Dataset ... ", str(i + 1), '번째 파일', str(k + 1), "Dataset ...")
                        #    print("Testing Time .... ", test_time)
                        print('총 소요된 시간 ... : {:.2f}'.format(test_time))

        else:
            file_random = []

            for k in range(w_minor_size):
                random.seed(seed)
                ex = random.randint(0, len(file[i]) - 1)  # 폴더 안의 파일을 랜덤으로 추출 / list는 0부터 세기 때문에 -1해야됨
                while ex in file_random:
                    ex = random.randint(0, len(file[i]) - 1)  # ex : 1~ (폴더 안의 파일 갯수)의 정수 값을 랜덤으로 가짐
                file_random.append(ex)

                if file[i][ex].endswith('.csv'):
                    df = pd.read_csv(file[i][ex], encoding='cp949', header=None, low_memory=False)
                    # df_1 = df.iloc[1:, 1:2]

                    folder = os.listdir(data_path)[i]

                    y.append(folder)

                    data.append(df)
                    w_minor_len.append(df)

                    test_time = time.time() - start_time

                    if k % 10 == 0:
                        print("현재 불러오는 Dataset ... ", str(i + 1), '번째 파일', str(k + 1), "Dataset ...")
                        #    print("Testing Time .... ", test_time)
                        print('총 소요된 시간 ... : {:.2f}'.format(test_time))

    print('load_finish')

    data = np.array(data)

    ### -1~1 정규화 ################################
    data = 2*data-1
    ###############################################

    data = data.reshape(-1, sample_len)
    y = np.array(y)

    x = data[:, :].astype('float32')

    ##########정규화 여부 결정 ################################
    # x = x.reshape(len(x), -1, 1)
    #
    # for i in range(len(x)):
    #     x[i] = scaler.fit_transform(x[i])
    #
    # x = x.reshape(len(x),-1)
    ############################################################

    y = le.fit_transform(y)

    # a = (len(major_len) + len(s_minor_len))
    #
    # #X
    # major_x = x[:len(major_len)]
    # s_minor_x = x[len(major_len):a]
    # w_minor_x = x[a:]
    #
    # #Y
    # major_y = y[:len(major_len)]
    # major_y = major_y.reshape(-1)
    #
    # s_minor_y = y[len(major_len):a]
    # s_minor_y = s_minor_y.reshape(-1)
    #
    # w_minor_y = y[a:]
    # w_minor_y = w_minor_y.reshape(-1)

    return x,y
    # return major_x,major_y

#1D_CNN용 - sample_len별로 minor만 load(label - 1,2,3,4,5,6)
def ONE_mi_sample_Read(data_path, major_size,s_minor_size, w_minor_size,sample_len,seed):
    # scaler = MinMaxScaler()  # 0~1 정규화
    le = LabelEncoder()

    os.chdir(data_path)

    path = data_path + '\*'  # 상위 폴더 경로 설정

    folder_list = glob.glob(path)  # 폴더 리스트 설정

    file = []

    for i in range(len(folder_list)):
        file_path = folder_list[i] + '\*'
        file.append(glob.glob(file_path))  # file에 각 폴더 별 csv파일 불러오기

    start_time = time.time()

    major_len = []
    s_minor_len = []
    w_minor_len = []
    data = []

    for i in range(len(file)):
        if i == 0:

            file_random = []
            y = []

            for j in range(major_size):
                random.seed(seed)
                ex = random.randint(0, len(file[i]) - 1)  # 폴더 안의 파일을 랜덤으로 추출 / list는 0부터 세기 때문에 -1해야됨
                while ex in file_random:
                    ex = random.randint(0, len(file[i]) - 1)  # ex : 1~ (폴더 안의 파일 갯수)의 정수 값을 랜덤으로 가짐
                file_random.append(ex)

                if file[i][ex].endswith('.csv'):
                    df = pd.read_csv(file[i][ex], encoding='cp949', header=None, low_memory=False)
                    # df_1 = df.iloc[1:, 1:2]

                    folder = os.listdir(data_path)[i]

                    y.append(folder)

                    data.append(df)
                    major_len.append(df)

                    test_time = time.time() - start_time
                    if j%100 == 0:
                        print("현재 불러오는 Dataset ... ", str(i + 1), '번째 파일', str(j + 1), "Dataset ...")
                        #    print("Testing Time .... ", test_time)
                        print('총 소요된 시간 ... : {:.2f}'.format(test_time))

        elif 1<=i<=3:
            file_random = []

            for k in range(s_minor_size):
                random.seed(seed)
                ex = random.randint(0, len(file[i]) - 1)  # 폴더 안의 파일을 랜덤으로 추출 / list는 0부터 세기 때문에 -1해야됨
                while ex in file_random:
                    ex = random.randint(0, len(file[i]) - 1)  # ex : 1~ (폴더 안의 파일 갯수)의 정수 값을 랜덤으로 가짐
                file_random.append(ex)

                if file[i][ex].endswith('.csv'):
                    df = pd.read_csv(file[i][ex], encoding='cp949', header=None, low_memory=False)
                    # df_1 = df.iloc[1:, 1:2]

                    folder = os.listdir(data_path)[i]

                    y.append(folder)

                    data.append(df)
                    s_minor_len.append(df)

                    test_time = time.time() - start_time

                    if k % 10 == 0:
                        print("현재 불러오는 Dataset ... ", str(i + 1), '번째 파일', str(k + 1), "Dataset ...")
                        #    print("Testing Time .... ", test_time)
                        print('총 소요된 시간 ... : {:.2f}'.format(test_time))

        else:
            file_random = []

            for k in range(w_minor_size):
                random.seed(seed)
                ex = random.randint(0, len(file[i]) - 1)  # 폴더 안의 파일을 랜덤으로 추출 / list는 0부터 세기 때문에 -1해야됨
                while ex in file_random:
                    ex = random.randint(0, len(file[i]) - 1)  # ex : 1~ (폴더 안의 파일 갯수)의 정수 값을 랜덤으로 가짐
                file_random.append(ex)

                if file[i][ex].endswith('.csv'):
                    df = pd.read_csv(file[i][ex], encoding='cp949', header=None, low_memory=False)
                    # df_1 = df.iloc[1:, 1:2]

                    folder = os.listdir(data_path)[i]

                    y.append(folder)

                    data.append(df)
                    w_minor_len.append(df)

                    test_time = time.time() - start_time

                    if k % 10 == 0:
                        print("현재 불러오는 Dataset ... ", str(i + 1), '번째 파일', str(k + 1), "Dataset ...")
                        #    print("Testing Time .... ", test_time)
                        print('총 소요된 시간 ... : {:.2f}'.format(test_time))

    print('load_finish')

    data = np.array(data)
    ########-1~1 정규화 ######################

    data = 2*data -1

    ######################################
    data = data.reshape(-1, sample_len)
    y = np.array(y)

    x = data[:, :].astype('float32')

    ##########정규화 여부 결정 ################################
    # x = x.reshape(len(x), -1, 1)
    #
    # for i in range(len(x)):
    #     x[i] = scaler.fit_transform(x[i])
    #
    # x = x.reshape(len(x),-1)
    ############################################################

    y = le.fit_transform(y)

    a = (len(major_len) + len(s_minor_len))

    #X
    major_x = x[:len(major_len)]
    s_minor_x = x[len(major_len):a]
    w_minor_x = x[a:]

    #Y
    major_y = y[:len(major_len)]
    major_y = major_y.reshape(-1)

    s_minor_y = y[len(major_len):a]
    s_minor_y = s_minor_y.reshape(-1)

    w_minor_y = y[a:]
    w_minor_y = w_minor_y.reshape(-1)

    return s_minor_x,s_minor_y,w_minor_x,w_minor_y


#1D_C_GAN용 - sample_len별로 minor만 load(label - 0,1,2,3,4,5)
def CGAN_mi_sample_Read(data_path, data_size,sample_len):
    scaler = MinMaxScaler()  # 0~1 정규화
    le = LabelEncoder()

    os.chdir(data_path)
    # os.chdir('D:/bearing/bearing_data')

    path = data_path + '\*'  # 상위 폴더 경로 설정
    # path = 'D:/bearing/bearing_data' + '\*'

    folder_list = glob.glob(path)  # 폴더 리스트 설정

    file = []

    for i in range(len(folder_list)):
        file_path = folder_list[i] + '\*'
        file.append(glob.glob(file_path))  # file에 각 폴더 별 csv파일 불러오기

    start_time = time.time()

    data_len = []
    data = []

    y = []

    for i in range(len(file)):
        if i!=0:
            file_random = []

            for k in range(data_size):
                ex = random.randint(0, len(file[i]) - 1)  # 폴더 안의 파일을 랜덤으로 추출 / list는 0부터 세기 때문에 -1해야됨
                while ex in file_random:
                    ex = random.randint(0, len(file[i]) - 1)  # ex : 1~ (폴더 안의 파일 갯수)의 정수 값을 랜덤으로 가짐
                file_random.append(ex)

                if file[i][ex].endswith('.csv'):
                    df = pd.read_csv(file[i][ex], encoding='cp949', header=None, low_memory=False)
                    # df_1 = df.iloc[1:, 1:2]

                    folder = os.listdir(data_path)[i]

                    y.append(folder)

                    data.append(df)
                    data_len.append(df)

                    test_time = time.time() - start_time

                    if k % 10 == 0:
                        print("현재 불러오는 Dataset ... ", str(i + 1), '번째 파일', str(k + 1), "Dataset ...")
                        #    print("Testing Time .... ", test_time)
                        print('총 소요된 시간 ... : {:.2f}'.format(test_time))

    print('load_finish')

    data = np.array(data)
    data = data.reshape(-1, sample_len)
    y = np.array(y)

    x = data[:, :].astype('float32')

    ##########정규화 여부 결정 ################################
    # x = x.reshape(len(x), -1, 1)
    #
    # for i in range(len(x)):
    #     x[i] = scaler.fit_transform(x[i])
    #
    # x = x.reshape(len(x),-1)
    ############################################################

    y = le.fit_transform(y)

    return x,y

#1D_CNN용 - major를 sample_len별로  array로 load
def ONE_sample_Read(data_path):
    path_x = os.path.join(data_path,'Major_x.npy')
    path_y = os.path.join(data_path,'Major_y.npy')

    Major_x = np.load(path_x)
    Major_y = np.load(path_y)

    np.random.seed(42)
    np.random.shuffle(Major_x)
    np.random.shuffle(Major_y)


    # (-1~1) 정규화 -> 23.08.01 기준으로 사용 안함 만약 성능 안 나올시 다시 사용
    # Major_x = 2*Major_x-1

    return Major_x,Major_y

#위에꺼를 mj뿐만 아니라 모든 class에도 쓸수 있도록 변경 - 나중에 모든 실험에서 이걸로 변경
def ONE_sample_Read_2(data_path,x_data,y_data):
    path_x = os.path.join(data_path, x_data +'.npy')
    path_y = os.path.join(data_path, y_data +'.npy')

    x = np.load(path_x, allow_pickle=True)
    y = np.load(path_y, allow_pickle=True)

    np.random.seed(42)
    np.random.shuffle(x)

    x = x[:]
    y = y[:]

    return x,y

#G->generator
def G_ONE_Imbal_class_Read(data_path, size):
    scaler = MinMaxScaler()  # 0~1 정규화
    le = LabelEncoder()

    os.chdir(data_path)      # 경로를 입력하세요

    path = data_path + '\*'         # 상위 폴더 경로 설정
    folder_list = glob.glob(path)   # 폴더 리스트 설정

    file = []

    for i in range(len(folder_list)):
        file_path = folder_list[i] + '\*'
        file.append(glob.glob(file_path))  # file에 각 폴더 별 csv파일 불러오기

    start_time = time.time()

    minor_len = []
    data = []
    y = []

    for i in range(len(file)):

        file_random = []

        for j in range(size):
            ex = random.randint(0, len(file[i]) - 1)  # 폴더 안의 파일을 랜덤으로 추출 / list는 0부터 세기 때문에 -1해야됨
            while ex in file_random:
                ex = random.randint(0, len(file[i]) - 1)  # ex : 1~ (폴더 안의 파일 갯수)의 정수 값을 랜덤으로 가짐
            file_random.append(ex)

            if file[i][ex].endswith('.csv'):
                df = pd.read_csv(file[i][ex],encoding='cp949', header=None,low_memory=False)
                df_1 = df.iloc[1:]

                folder = os.listdir(data_path)[i]

                y.append(folder)

                data.append(df_1)
                minor_len.append(df_1)

                test_time = time.time() - start_time
                print("현재 불러오는 Dataset ... ", str(i + 1), '번째 파일', str(j + 1), "Dataset ...")
                #    print("Testing Time .... ", test_time)
                print('총 소요된 시간 ... : {:.2f}'.format(test_time))

    data = np.array(data)
    data = data.squeeze()
    generator_x = data[:, :].astype('float32')

    ######## 정규화 ###############################################
    # generator_x = generator_x.reshape(len(generator_x), -1, 1)
    #
    # for i in range(len(generator_x)):
    #     generator_x[i] = scaler.fit_transform(generator_x[i])
    #
    # generator_x = generator_x.reshape(len(generator_x), -1)
    #############################################################

    y = np.array(y)
    y = le.fit_transform(y)
    generator_y = y + 1

    return generator_x, generator_y

# 폴더 안의 데이터 전부 로드 - 경로를 클래스별 파일까지 지정해줘야됨
def G_Folder_data_Read(data_path, size,signal_label):
    scaler = MinMaxScaler()  # 0~1 정규화
    le = LabelEncoder()

    os.chdir(data_path)  # 경로를 입력하세요

    path = data_path + '\*'  # 상위 폴더 경로 설정
    file_list = glob.glob(path)

    start_time = time.time()

    file = []
    y = []
    data = []

    for i in range(size):

        file_random = []

        ex = random.randint(1, len(file_list[i]) - 1)  # 폴더 안의 파일을 랜덤으로 추출 / list는 0부터 세기 때문에 -1해야됨
        while ex in file_random:
            ex = random.randint(1, len(file_list[i]) - 1)  # ex : 1~ (폴더 안의 파일 갯수)의 정수 값을 랜덤으로 가짐
        file_random.append(ex)

        if file_list[ex].endswith('.csv'):  # 해당 폴더의 확장자가 csv일 경우에만 불러오기, endswith()=끝부분 조건

            # 해당 폴더의 모든 csv 파일을 data에 저장
            df = pd.read_csv(file_list[ex], header=None)
            df_1 = df.iloc[1:]

            data.append(df_1)
            test_time = time.time() - start_time
            print("현재 불러오는 Dataset ... ", str(i + 1), '번째')
            print("소요된 시간 .... , {:.3f}".format(test_time))

    data = np.array(data)
    data = data.squeeze()
    generator_x = data[:, :].astype('float32')

    ######## 정규화 ###############################################
    # generator_x = generator_x.reshape(len(generator_x), -1, 1)
    #
    # for i in range(len(generator_x)):
    #     generator_x[i] = scaler.fit_transform(generator_x[i])
    #
    # generator_x = generator_x.reshape(len(generator_x), -1)
    #############################################################

    generator_y = np.full((size,), signal_label) # SB(1) ~순으로 label 부여
    print('finish')

    return generator_x, generator_y

#1D_CNN용 -
def ONE_Imbal_class_save(data_path, major_size, minor_size):
    scaler = MinMaxScaler()  # 0~1 정규화
    le = LabelEncoder()

    os.chdir(data_path)
    # os.chdir('D:/bearing/bearing_data')

    path = data_path + '\*'  # 상위 폴더 경로 설정
    # path = 'D:/bearing/bearing_data' + '\*'

    folder_list = glob.glob(path)  # 폴더 리스트 설정

    file = []

    for i in range(len(folder_list)):
        file_path = folder_list[i] + '\*'
        file.append(glob.glob(file_path))  # file에 각 폴더 별 csv파일 불러오기

    start_time = time.time()

    major_len = []
    minor_len = []
    data = []

    for i in range(len(file)):
        if i == 0:

            file_random = []
            y = []

            for j in range(major_size):
                ex = random.randint(0, len(file[i]) - 1)  # 폴더 안의 파일을 랜덤으로 추출 / list는 0부터 세기 때문에 -1해야됨
                while ex in file_random:
                    ex = random.randint(0, len(file[i]) - 1)  # ex : 1~ (폴더 안의 파일 갯수)의 정수 값을 랜덤으로 가짐
                file_random.append(ex)

                if file[i][ex].endswith('.csv'):
                    df = pd.read_csv(file[i][ex], encoding='cp949', header=None, low_memory=False)
                    df_1 = df.iloc[1:, 1:2]

                    folder = os.listdir(data_path)[i]

                    y.append(folder)

                    data.append(df_1)
                    major_len.append(df_1)

                    test_time = time.time() - start_time
                    print("현재 불러오는 Dataset ... ", str(i + 1), '번째 파일', str(j + 1), "Dataset ...")
                    #    print("Testing Time .... ", test_time)
                    print('총 소요된 시간 ... : {:.2f}'.format(test_time))

        else:
            file_random = []

            for k in range(minor_size):
                ex = random.randint(0, len(file[i]) - 1)  # 폴더 안의 파일을 랜덤으로 추출 / list는 0부터 세기 때문에 -1해야됨
                while ex in file_random:
                    ex = random.randint(0, len(file[i]) - 1)  # ex : 1~ (폴더 안의 파일 갯수)의 정수 값을 랜덤으로 가짐
                file_random.append(ex)

                if file[i][ex].endswith('.csv'):
                    df = pd.read_csv(file[i][ex], encoding='cp949', header=None, low_memory=False)
                    df_1 = df.iloc[1:, 1:2]

                    folder = os.listdir(data_path)[i]

                    y.append(folder)

                    data.append(df_1)
                    minor_len.append(df_1)

                    test_time = time.time() - start_time
                    print("현재 불러오는 Dataset ... ", str(i + 1), '번째 파일', str(k + 1), "Dataset ...")
                    #    print("Testing Time .... ", test_time)
                    print('총 소요된 시간 ... : {:.2f}'.format(test_time))

    data = np.array(data)
    data = data.reshape(-1, 512000)
    y = np.array(y)

    x = data[:, :].astype('float32')

    ##########정규화 여부 결정 ################################
    # x = x.reshape(len(x), -1, 1)
    #
    # for i in range(len(x)):
    #     x[i] = scaler.fit_transform(x[i])
    #
    # x = x.reshape(len(x),-1)
    ############################################################

    y = le.fit_transform(y)

    major_x = x[:len(major_len)]
    minor_x = x[len(major_len):]

    major_y = y[:len(major_len)]
    major_y = major_y.reshape(-1)

    minor_y = y[len(major_len):]
    minor_y = minor_y.reshape(-1)

    return major_x,major_y,minor_x,minor_y

#50짜리 signal을 단위 샘플로 잘라서 저장 - 정규화시 50초짜리를 하나의 샘플로보고 하나를 통째로 정규화
def Signal_to_csv_1(data_path,data_type_order,data_num,sample_len):
    scaler = MinMaxScaler()  # 0~1 정규화
    le = LabelEncoder()

    path = data_path + '\*'  # 상위 폴더 경로 설정

    folder_list = glob.glob(path)  # 폴더 리스트 설정

    file = []

    for i in range(len(folder_list)):
        file_path = folder_list[i] + '\*'
        file.append(glob.glob(file_path))  # file에 각 폴더 별 csv파일 불러오기

    start_time = time.time()

    major_len = []
    minor_len = []

    for i in range(len(file)):
        if i == data_type_order:  #data_type_order-> 데이터가 저장되어있는 순서 N(0), SB(1) ......

            file_random = []
            y = []

            for j in range(data_num):
                data = []

                ex = random.randint(0, len(file[i]) - 1)  # 폴더 안의 파일을 랜덤으로 추출 / list는 0부터 세기 때문에 -1해야됨
                while ex in file_random:
                    ex = random.randint(0, len(file[i]) - 1)  # ex : 1~ (폴더 안의 파일 갯수)의 정수 값을 랜덤으로 가짐
                file_random.append(ex)

                if file[i][ex].endswith('.csv'):
                    df = pd.read_csv(file[i][ex], encoding='cp949', header=None, low_memory=False)
                    df_1 = df.iloc[1:, 1:2]

                    folder = os.listdir(data_path)[i]

                    y.append(folder)

                    data.append(df_1)
                    major_len.append(df_1)

                    test_time = time.time() - start_time
                    print("현재 불러오는 Dataset ... ", str(i + 1), '번째 파일', str(j + 1), "Dataset ...")
                    #    print("Testing Time .... ", test_time)
                    print('총 소요된 시간 ... : {:.2f}'.format(test_time))

                    data = np.array(data)
                    data = data[:, :].astype('float32')
                    ##########정규화 여부 결정(50초를 하나의 instance로 보고 50초짜리 csv파일을 통째로 정규화) ################################
                    # data = data.reshape(len(data), -1, 1)
                    #
                    # for g in range(len(data)):
                    #     data[g] = scaler.fit_transform(data[g])
                    #
                    # data = data.reshape(len(data), -1)
                    ############################################################
                    data = data.reshape(-1, sample_len)
                    data_trans=data.T

                    df = pd.DataFrame(data_trans)

                    for k in range(len(data)):
                        df[k].to_csv('D:/bearing/bearing_data/not_normalization/10240/WOD/sample_{}_{}.csv'.format(j,k), index=False,header=None)

            print('finish')

##50짜리 signal을 단위 샘플로 잘라서 저장 - 정규화시 단위샘플로 자른 후 정규화
def Signal_to_csv_2(data_path, data_type_order, data_num, sample_len,signal_type):
    scaler = MinMaxScaler()  # 0~1 정규화
    le = LabelEncoder()

    # os.chdir()
    # os.chdir('D:/bearing/bearing_data/original')

    path = data_path + '\*'  # 상위 폴더 경로 설정
    # path = 'D:/bearing/bearing_data' + '\*'

    folder_list = glob.glob(path)  # 폴더 리스트 설정

    file = []

    for i in range(len(folder_list)):
        file_path = folder_list[i] + '\*'
        file.append(glob.glob(file_path))  # file에 각 폴더 별 csv파일 불러오기

    start_time = time.time()

    major_len = []
    minor_len = []

    for i in range(len(file)):
        if i == data_type_order:  # data_type_order-> 데이터가 저장되어있는 순서 N(0), SB(1) ......

            file_random = []
            y = []

            for j in range(data_num):
                data = []

                ex = random.randint(0, len(file[i]) - 1)  # 폴더 안의 파일을 랜덤으로 추출 / list는 0부터 세기 때문에 -1해야됨
                while ex in file_random:
                    ex = random.randint(0, len(file[i]) - 1)  # ex : 1~ (폴더 안의 파일 갯수)의 정수 값을 랜덤으로 가짐
                file_random.append(ex)

                if file[i][ex].endswith('.csv'):
                    df = pd.read_csv(file[i][ex], encoding='cp949', header=None, low_memory=False)
                    df_1 = df.iloc[1:, 1:2]

                    folder = os.listdir(data_path)[i]

                    y.append(folder)

                    data.append(df_1)
                    major_len.append(df_1)

                    test_time = time.time() - start_time
                    print("현재 불러오는 Dataset ... ", str(i + 1), '번째 파일', str(j + 1), "Dataset ...")
                    #    print("Testing Time .... ", test_time)
                    print('총 소요된 시간 ... : {:.2f}'.format(test_time))

                    data = np.array(data)
                    data = data[:, :].astype('float32')

                    data = data.reshape(-1, sample_len)
                    ######정규화 여부 결정########################
                    data = data.reshape(len(data), -1, 1)

                    for g in range(len(data)):
                        data[g] = scaler.fit_transform(data[g])

                    data = data.reshape(len(data), -1)
                    ############################################
                    data_trans = data.T

                    df = pd.DataFrame(data_trans)

                    for k in range(len(data)):
                        os.chdir('D:/Data/signal_data/csv/normalization/10240')
                        PATH = os.getcwd()
                        csv_name = 'sample_{}_{}.csv'.format(j, k)
                        save_csv_path = os.path.join(PATH, signal_type, csv_name)

                        df[k].to_csv(save_csv_path,index=False, header=None)

            print('finish')


'## Save 경로------------------------------------------------------------------------------------------------------------'
def Save_route(epoch,signal_type):
    for i in range(epoch):
        os.chdir('C:/Users/com/Desktop/pytorch')
        PATH = os.getcwd()
        sub_path = 'model/save/GAN/signal/normal/10240'

        model_name = 'dcgan_netG_{}.pth'.format(i)
        save_path = os.path.join(PATH, sub_path,signal_type, model_name)

    return



'## 안쓰는 것-------------------------------------------------------------------------------------------------------------'

# 하위 디렉토리 돌면서 데이터 전부 로드
def Sub_dir_Read(data_path):
    os.chdir(data_path) # 경로를 입력하세요

    path = data_path+'\*'  # 상위 폴더 경로 설정
    folder_list = glob.glob(path)  # 폴더 리스트 설정

    file = []

    for i in range(len(folder_list)):
        file_path = folder_list[i] + '\*'
        file.append(glob.glob(file_path))  # file에 각 폴더 별 csv파일 불러오기

    start_time = time.time()

    data = []

    for i in range(len(file)):

        for j in range(len(file[i])):

            if file[i][j].endswith('.csv'):
                df = pd.read_csv(file[i][j], header=None)
                df_1 = df.iloc[1:, 1:]
                data.append(df_1)

                test_time = time.time() - start_time
                print("현재 불러오는 Dataset ... ", str(i+1), '번째', str(j+1), "Dataset ...")
                print("Testing Time .... ", test_time)
    return data

# 하위 디렉토리 돌면서 데이터 원하는 갯수만 로드
def Sub_dir_sample_Read(data_path,file_sample_size):
#    os.chdir('D:/spec_1sec')  # 경로를 입력하세요
#     os.chdir(data_path)

#    path = 'D:/spec_1sec\*'  # 상위 폴더 경로 설정
    path = data_path+'\*'
    folder_list = glob.glob(path)  # 폴더 리스트 설정

    file = []

    for i in range(len(folder_list)):
        file_path = folder_list[i] + '\*'
        file.append(glob.glob(file_path))  # file에 각 폴더 별 csv파일 불러오기

    start_time = time.time()

    data = []

    for i in range(len(file)):

        file_random=[]

        for j in range(file_sample_size):
            ex = random.randint(1, len(file[i])-1)   #폴더 안의 파일을 랜덤으로 추출 / list는 0부터 세기 때문에 -1해야됨
            while ex in file_random:
                ex = random.randint(1, len(file[i])-1) # ex : 1~ (폴더 안의 파일 갯수)의 정수 값을 랜덤으로 가짐
            file_random.append(ex)

            if file[i][ex].endswith('.csv'):
                df = pd.read_csv(file[i][ex], header=None)
                # df_1 = df.iloc[1:, 1:]
                data.append(df)

                test_time = time.time() - start_time
                print("현재 불러오는 Dataset ... ", str(i+1), '번째 파일', str(j+1), "Dataset ...")
            #    print("Testing Time .... ", test_time)
                print('총 소요된 시간 ... : {:.2f}'.format(test_time))
    return data

