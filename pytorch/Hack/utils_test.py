import os
import glob
import csv
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import KernelPCA
from matplotlib import pyplot as plt
from sklearn.cluster import DBSCAN
from scipy.signal import savgol_filter
from scipy import io
from sklearn.preprocessing import MinMaxScaler

x_path = 'C:\\Users\\com\\Desktop\\Hack\\data\\CNN\\x\\case1'  #case별 x path
y_path = 'C:\\Users\\com\\Desktop\\Hack\\data\\CNN\\y\\case1'      # plt할 data path / case_run 상위 폴더




def load_x(path):
    #
    # 데이터 상위 폴더로 경로 설정

    os.chdir(path)

    path = path + '\*'
    folder_list = glob.glob(path)  # case에 해당하는 run 8개 리스트
    case_run = []                  # 각 run의 공구별 csv 리스트

    for i in range(len(folder_list)):
        folder_path = folder_list[i] + '\*'
        # if glob.glob(folder_path).endswith('.csv'):
        case_run.append(glob.glob(folder_path))  # 각 폴더 별 csv파일 불러오기


    temEM = []
    sixteenREM = []
    sixEM = []
    eightEM = []

    for i in range(len(case_run)):

        for j in range(len(case_run[i])):

            tool_name = os.listdir(folder_list[i])[j]
            # tool_name = os.listdir(folder_list[0])[0]

            if '10EM' in tool_name:

                csv_path = case_run[i][j]
                # csv_path = case_run[2][0]

                if csv_path.endswith('.csv'):
                    f = open(csv_path, encoding='utf8')
                    reader = csv.reader(f)

                    csv_list = []

                    for read in reader:
                        csv_list.append(read)
                    f.close()

                    log_df = pd.DataFrame(csv_list)
                    len_ = len(log_df[0])
                    len_ = int(len_/2)

                    log_df_1 = log_df.iloc[int(len_/2)-512:int(len_/2)+512] #데이터의 timestamp 중앙을 기준으로 데이터를 지름
                    log_df_1 = log_df_1.to_numpy()

                    temEM.append(log_df_1)

            if '16REM' in tool_name:

                csv_path = case_run[i][j]
                # csv_path = case_run[2][0]

                if csv_path.endswith('.csv'):
                    f = open(csv_path, encoding='utf8')
                    reader = csv.reader(f)

                    csv_list = []

                    for read in reader:
                        csv_list.append(read)
                    f.close()

                    log_df = pd.DataFrame(csv_list)
                    len_ = len(log_df[0])
                    len_ = int(len_ / 2)

                    log_df_1 = log_df.iloc[int(len_ / 2) - 512:int(len_ / 2) + 512]  # 데이터의 timestamp 중앙을 기준으로 데이터를 지름
                    log_df_1 = log_df_1.to_numpy()

                    sixteenREM.append(log_df_1)

            if '6EM' in tool_name:

                csv_path = case_run[i][j]
                # csv_path = case_run[2][0]

                if csv_path.endswith('.csv'):
                    f = open(csv_path, encoding='utf8')
                    reader = csv.reader(f)

                    csv_list = []

                    for read in reader:
                        csv_list.append(read)
                    f.close()

                    log_df = pd.DataFrame(csv_list)
                    len_ = len(log_df[0])
                    len_ = int(len_ / 2)

                    log_df_1 = log_df.iloc[int(len_ / 2) - 512:int(len_ / 2) + 512]  # 데이터의 timestamp 중앙을 기준으로 데이터를 지름
                    log_df_1 = log_df_1.to_numpy()

                    sixEM.append(log_df_1)

            if '8EM' in tool_name:

                csv_path = case_run[i][j]
                # csv_path = case_run[2][0]

                if csv_path.endswith('.csv'):
                    f = open(csv_path, encoding='utf8')
                    reader = csv.reader(f)

                    csv_list = []

                    for read in reader:
                        csv_list.append(read)
                    f.close()

                    log_df = pd.DataFrame(csv_list)
                    len_ = len(log_df[0])
                    len_ = int(len_ / 2)

                    log_df_1 = log_df.iloc[int(len_ / 2) - 512:int(len_ / 2) + 512]  # 데이터의 timestamp 중앙을 기준으로 데이터를 지름
                    log_df_1 = log_df_1.to_numpy()

                    eightEM.append(log_df_1)

    tr_temEM = np.array(temEM)
    sixteenREM = np.array(sixteenREM)
    sixEM = np.array(sixEM)
    eightEM = np.array(eightEM)

    return tr_temEM, sixteenREM, sixEM, eightEM

ten_em_x, sixteen_rem_x, six_em_x, eight_em_x = load_x(x_path)

def load_y(path):

    # 데이터 상위 폴더로 경로 설정

    os.chdir(y_path)

    path = y_path + '\*'
    folder_list = glob.glob(path)  # 폴더 리스트

    csv_path = folder_list[0]

    if csv_path.endswith('.csv'):
        f = open(csv_path, encoding='utf8')
        reader = csv.reader(f)

        csv_list = []

        for read in reader:
            csv_list.append(read)
        f.close()

        log_df = pd.DataFrame(csv_list)

        # if tool_type == '10EM':
        ten_em_y = log_df.iloc[[0,4,8,12,16,20,21,28]]  # 각각 C1, A1, A2
        ten_em_y = ten_em_y.to_numpy()

        # if tool_type == '16EM':
        sixteen_rem_y = log_df.iloc[[1,5,9,13,17,21,25,29]]  # 각각 C1, A1, A2
        sixteen_rem_y = sixteen_rem_y.to_numpy()

        # if tool_type == '6EM':
        six_em_y = log_df.iloc[[2, 6, 10, 14, 18, 22, 26, 30]]  # 각각 C1, A1, A2
        six_em_y = six_em_y.to_numpy()

        # if tool_type == '8EM':
        eight_em_y = log_df.iloc[[3, 7, 11, 15, 19, 23, 27, 31]]  # 각각 C1, A1, A2
        eight_em_y = eight_em_y.to_numpy()

        return ten_em_y,sixteen_rem_y,six_em_y,eight_em_y

ten_em_y,sixteen_rem_y,six_em_y,eight_em_y = load_y(y_path)