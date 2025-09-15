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
from sklearn.preprocessing import MinMaxScaler
from scipy import io

'# 1 - 데이터 전처리 이상치 제거'
'# 2 - 이상치 제거 plot'

raw_path = 'C:\\Users\\com\\Desktop\\Hack\\data\\preprocessing\\Machining_data\\normalize'
save_path = 'C:\\Users\\com\\Desktop\\Hack\\data\CNN\\x'
load_path = 'C:\\Users\\com\\Desktop\\Hack\\data\\preprocessing\\Machining_data\\not_normalize'

plt_load_path = 'C:\\Users\\com\\Desktop\\Hack\\data\\preprocessing\\Machining_data\\normalize'     # plt할 data path / case_run 상위 폴더
plt_save_parent_path = 'C:\\Users\\com\\Desktop\\Hack\\data\\plt\\이상치_제거\\A2'                    # case_run 상위 폴더


# machining에서 C1, A1, A2만 추출
def Machining_processing(path, save_path):
    #
    # 데이터 상위 폴더로 경로 설정

    os.chdir(path)

    path = path + '\*'
    folder_list = glob.glob(path)  # 폴더 리스트

    csv_file = []

    for i in range(len(folder_list)):
        folder_path = folder_list[i] + '\*'
        # if glob.glob(folder_path).endswith('.csv'):
        csv_file.append(glob.glob(folder_path))  # 각 폴더 별 csv파일 불러오기


    for i in range(len(csv_file)):

        for j in range(len(csv_file[i])):

            csv_path = csv_file[i][j]

            if csv_path.endswith('.csv'):
                f = open(csv_path, encoding='utf8')
                reader = csv.reader(f)

                csv_list = []

                for read in reader:
                    csv_list.append(read)
                f.close()

                log_df = pd.DataFrame(csv_list)
                log_df = log_df.iloc[1:, [14, 29, 33, 36]] #각각 spindle load ,C1, A1, A2

                # csv_name = os.listdir(folder_list[i])[j]
                csv_name = os.listdir(folder_list[i])[j]

                folder_path = folder_list[i].split('\\')
                folder_path = folder_path[-1]
                folder_path = os.path.join(save_path, folder_path)

                if not os.path.exists(folder_path):
                    os.mkdir(folder_path)

                log_df.to_csv(os.path.join(folder_path, csv_name), index=False, header=False)

#C1, A1, A2만 추출하고 같은 공구끼리 concat
def machining_processing_2(path, save_path):

    # 데이터 상위 폴더로 경로 설정

    os.chdir(path)

    path = path + '\*'
    folder_list = glob.glob(path)  # 폴더 리스트

    csv_file = []

    for i in range(len(folder_list)):
        folder_path = folder_list[i] + '\*'
        # if glob.glob(folder_path).endswith('.csv'):
        csv_file.append(glob.glob(folder_path))  # 각 폴더 별 csv파일 불러오기

    for i in range(len(csv_file)):

        folder_path = folder_list[i].split('\\')
        folder_path = folder_path[-1]
        folder_path = os.path.join(save_path, folder_path)

        if not os.path.exists(folder_path):
            os.mkdir(folder_path)

        ten_EM =[]
        eight_EM = []

        for j in range(len(csv_file[i])):

            csv_name = os.listdir(folder_list[i])[j]
            csv_name = csv_name[:-6]
            csv_name = os.path.join(folder_path,csv_name + '.csv')

            if '10EM' in csv_name:
                csv_path = csv_file[i][j]

                if csv_path.endswith('.csv'):
                    f = open(csv_path, encoding='utf8')
                    reader = csv.reader(f)

                    csv_list = []

                    for read in reader:
                        csv_list.append(read)
                    f.close()

                    log_df = pd.DataFrame(csv_list)
                    log_df = log_df.iloc[1:, [29, 33, 36]] #각각 C1, A1, A2

                    ten_EM.append(log_df)

                ten_em_csv_name = csv_name

            if '8EM' in csv_name:
                csv_path = csv_file[i][j]

                if csv_path.endswith('.csv'):
                    f = open(csv_path, encoding='utf8')
                    reader = csv.reader(f)

                    csv_list = []

                    for read in reader:
                        csv_list.append(read)
                    f.close()

                    log_df = pd.DataFrame(csv_list)
                    log_df = log_df.iloc[1:, [29, 33, 36]] #각각 C1, A1, A2

                    eight_EM.append(log_df)

                    eight_em_csv_name = csv_name

            else:
                csv_path = csv_file[i][j]

                if csv_path.endswith('.csv'):
                    f = open(csv_path, encoding='utf8')
                    reader = csv.reader(f)

                    csv_list = []

                    for read in reader:
                        csv_list.append(read)
                    f.close()

                    log_df = pd.DataFrame(csv_list)
                    log_df = log_df.iloc[1:, [29, 33, 36]]  # 각각 C1, A1, A2

                    log_df.to_csv(os.path.join(folder_path, csv_name), index=False, header=False)

        sum_tem_EM = pd.concat([ten_EM[0], ten_EM[1]], axis=0)
        sum_tem_EM.to_csv(os.path.join(folder_path, ten_em_csv_name), index=False, header=False)

        sum_eight_EM = pd.concat([eight_EM[0], eight_EM[1]], axis=0)
        sum_eight_EM.to_csv(os.path.join(folder_path, eight_em_csv_name), index=False, header=False)

#단순히 앞뒤 3개씩 잘라서 저장
def New_machining_processing_3(path, save_path):

    # 데이터 상위 폴더로 경로 설정

    os.chdir(path)

    path = path + '\*'
    folder_list = glob.glob(path)  # 폴더 리스트

    csv_file = []

    for i in range(len(folder_list)):
        folder_path = folder_list[i] + '\*'
        # if glob.glob(folder_path).endswith('.csv'):
        csv_file.append(glob.glob(folder_path))  # 각 폴더 별 csv파일 불러오기


    for i in range(len(csv_file)):

        for j in range(len(csv_file[i])):

            csv_path = csv_file[i][j]

            if csv_path.endswith('.csv'):
                f = open(csv_path, encoding='utf8')
                reader = csv.reader(f)

                csv_list = []

                for read in reader:
                    csv_list.append(read)
                f.close()

                log_df = pd.DataFrame(csv_list)
                log_df = log_df.iloc[1:, ] #각각 spindle load ,C1, A1, A2
                log_df_2 = log_df.iloc[4:-3, ]  # 각각 spindle load ,C1, A1, A2
                log_df_name = log_df.iloc[:1, ]  # 각각 spindle load ,C1, A1, A2
                sum = pd.concat([log_df_name, log_df_2])


                # csv_name = os.listdir(folder_list[i])[j]
                csv_name = os.listdir(folder_list[i])[j]

                folder_path = folder_list[i].split('\\')
                folder_path = folder_path[-1]
                folder_path = os.path.join(save_path, folder_path)

                if not os.path.exists(folder_path):
                    os.mkdir(folder_path)

                sum.to_csv(os.path.join(folder_path, csv_name), index=False, header=False)

# C1, A1, A2만 있는 데이터에서 C1, A1, A2 각각 0~1로 정규화
def New_machining_processing_4(path, save_path):
    # 데이터 상위 폴더로 경로 설정
    os.chdir(path)

    path = path + '\*'
    folder_list = glob.glob(path)  # 폴더 리스트

    csv_file = []

    for i in range(len(folder_list)):
        folder_path = folder_list[i] + '\*'
        # if glob.glob(folder_path).endswith('.csv'):
        csv_file.append(glob.glob(folder_path))  # 각 폴더 별 csv파일 불러오기

    for i in range(len(csv_file)):

        for j in range(len(csv_file[i])):

            csv_path = csv_file[i][j]

            if csv_path.endswith('.csv'):
                f = open(csv_path, encoding='utf8')
                reader = csv.reader(f)

                csv_list = []

                for read in reader:
                    csv_list.append(read)
                f.close()

                log_df = pd.DataFrame(csv_list)
                log_df_2 = log_df.iloc[1:, ]  # raw nmae 제외
                log_df_name = log_df.iloc[:1, ]  # raw name

                '#29:c1 / 33:a1 / 36:a2 정규화'
                scaler = MinMaxScaler()  # 0~1 정규화

                c1 = log_df_2.iloc[:,29]
                c1_numpy = c1.to_numpy()
                c1_numpy = c1_numpy.reshape(len(c1_numpy), -1)
                c1_numpy = scaler.fit_transform(c1_numpy)
                c1_numpy = np.round(c1_numpy, 4)

                a1 = log_df_2.iloc[:, 33]
                a1_numpy = a1.to_numpy()
                a1_numpy = a1_numpy.reshape(len(a1_numpy), -1)
                a1_numpy = scaler.fit_transform(a1_numpy)
                a1_numpy = np.round(a1_numpy, 4)

                a2 = log_df_2.iloc[:, 36]
                a2_numpy = a2.to_numpy()
                a2_numpy = a2_numpy.reshape(len(a2_numpy), -1)
                a2_numpy = scaler.fit_transform(a2_numpy)
                a2_numpy = np.round(a2_numpy, 4)

                log_df_2 = log_df_2.to_numpy()

                c1_a1_a2 = np.concatenate([c1_numpy,a1_numpy,a2_numpy],axis=1)

                c1_a1_a2_2 = pd.DataFrame(c1_a1_a2)

                # raw_name + data
                normalize_data = pd.concat([log_df_name, c1_a1_a2_2])

                csv_name = os.listdir(folder_list[i])[j]

                folder_path = folder_list[i].split('\\')
                folder_path = folder_path[-1]
                folder_path = os.path.join(save_path, folder_path)

                if not os.path.exists(folder_path):
                    os.mkdir(folder_path)

                normalize_data.to_csv(os.path.join(folder_path, csv_name), index=False, header=False)

#앞뒤 3개씩 잘라서 저장 + (C1, A1, A2 각각 0~1로 정규화)
def New_machining_processing_5(path, save_path):
    # 데이터 상위 폴더로 경로 설정
    os.chdir(path)

    path = path + '\*'
    folder_list = glob.glob(path)  # 폴더 리스트

    csv_file = []

    for i in range(len(folder_list)):
        folder_path = folder_list[i] + '\*'
        # if glob.glob(folder_path).endswith('.csv'):
        csv_file.append(glob.glob(folder_path))  # 각 폴더 별 csv파일 불러오기

    for i in range(len(csv_file)):

        for j in range(len(csv_file[i])):

            csv_path = csv_file[i][j]

            if csv_path.endswith('.csv'):
                f = open(csv_path, encoding='utf8')
                reader = csv.reader(f)

                csv_list = []

                for read in reader:
                    csv_list.append(read)
                f.close()

                log_df = pd.DataFrame(csv_list)
                log_df_2 = log_df.iloc[4:-3, ]  # 전체에서 앞뒤 3씩 자름
                # log_df_2 = log_df.iloc[1:, ]  # 전체에서 앞뒤 3씩 안자름

                log_df_name = log_df.iloc[0:1, ]  # raw name
                sum = pd.concat([log_df_name, log_df_2])

                '#29:c1 / 33:a1 / 36:a2 정규화'
                scaler = MinMaxScaler()  # 0~1 정규화

                c1 = log_df_2.iloc[:, 29]
                c1_numpy = c1.to_numpy()
                c1_numpy = c1_numpy.reshape(len(c1_numpy), -1)
                c1_numpy = scaler.fit_transform(c1_numpy)
                c1_numpy = c1_numpy.reshape(len(c1_numpy))
                c1_numpy = np.round(c1_numpy, 4)

                a1 = log_df_2.iloc[:, 33]
                a1_numpy = a1.to_numpy()
                a1_numpy = a1_numpy.reshape(len(a1_numpy), -1)
                a1_numpy = scaler.fit_transform(a1_numpy)
                a1_numpy = a1_numpy.reshape(len(c1_numpy))
                a1_numpy = np.round(a1_numpy, 4)

                a2 = log_df_2.iloc[:, 36]
                a2_numpy = a2.to_numpy()
                a2_numpy = a2_numpy.reshape(len(a2_numpy), -1)
                a2_numpy = scaler.fit_transform(a2_numpy)
                a2_numpy = a2_numpy.reshape(len(c1_numpy))
                a2_numpy = np.round(a2_numpy, 4)

                log_df_2 = log_df_2.to_numpy()

                # 정규화 안된 C1, A1, A2 추출
                extract_log_df_2 = np.delete(log_df_2, (29, 33, 36), axis=1)

                # 정규화된 C1, A1, A2, 첨가
                add_log_df_2 = np.insert(extract_log_df_2, 29, c1_numpy, axis=1)
                add_log_df_2 = np.insert(add_log_df_2, 33, a1_numpy, axis=1)
                add_log_df_2 = np.insert(add_log_df_2, 36, a2_numpy, axis=1)

                add_log_df_2 = pd.DataFrame(add_log_df_2)

                # raw_name + data
                normalize_data = pd.concat([log_df_name, add_log_df_2])

                csv_name = os.listdir(folder_list[i])[j]

                folder_path = folder_list[i].split('\\')
                folder_path = folder_path[-1]
                folder_path = os.path.join(save_path, folder_path)

                if not os.path.exists(folder_path):
                    os.mkdir(folder_path)

                normalize_data.to_csv(os.path.join(folder_path, csv_name), index=False, header=False)

def signal_plt(load_path, plt_path,signal_type):
    os.chdir(load_path)

    path = load_path + '\*'
    load_path = glob.glob(load_path)  # 폴더 리스트

    folder_list = []

    for i in range(len(load_path)):
        folder_path = load_path[i] + '\*'
        # if glob.glob(folder_path).endswith('.csv'):
        folder_list.append(glob.glob(folder_path))  # file에 각 폴더 별 csv파일 불러오기


    for i in range(len(folder_list[0])):

        csv_path = folder_list[0][i] + '/*'
        csv_list = glob.glob((csv_path))

        data = []
        csv_name = []

        for j in range(len(csv_list)):
            if csv_list[j].endswith('.csv'):  # 해당 폴더의 확장자가 csv일 경우에만 불러오기, endswith()=끝부분 조건

                id = os.path.splitext(csv_list[j])[0]
                # id = os.path.splitext(csv_list[0])[0]

                id_1 = id.split('\\')[-1]

                # 해당 폴더의 모든 csv 파일을 data에 저장
                df = pd.read_csv(csv_list[j], encoding='cp949')
                # df = pd.read_csv(csv_list[0], encoding='cp949')

                # vibration & acoustic data만을 가져옴

                # if signal_type == 'spindle_load' :
                #     df_1 = df.iloc[:, 29:30]  # df.iloc = dataframe 인덱싱

                if signal_type == 'C1' :
                    df_1 = df.iloc[:, 29:30]  # df.iloc = dataframe 인덱싱

                if signal_type == 'A1':
                    df_1 = df.iloc[:, 33:34]  # df.iloc = dataframe 인덱싱

                if signal_type == 'A2':
                    df_1 = df.iloc[:, 36:37]  # df.iloc = dataframe 인덱싱

                data.append(df_1)
                csv_name.append(id_1)

        '# plot and save'

        # save path 설정
        os.chdir(plt_path)  # os.chdir(변경할 경로) 경로를 입력하세요
        case_run_path = folder_list[0][i].split('\\')
        case_run_path = case_run_path[-1]  #case_run 타입별

        plt_save_path = os.path.join(plt_path,case_run_path)

        if not os.path.exists(plt_save_path):
            os.mkdir(plt_save_path)

        for index in range(len(data)):

            signal = data[index] # index
            # signal = signal[:]  # spindle load가 시작 앞,뒤로 값이 높기 때문에 3칸씩 제외

            fig = plt.figure(dpi=100, figsize=(24,12))

            plt.plot(signal, linewidth=1)
            # plt.ylim([,])
            plt.title(csv_name[index])
            # plt.xlabel('time')
            # plt.ylabel('Amplitude')
            # plt.legend(labels=['vibration'], loc='best')
            plt.ioff()
            plt.savefig(plt_save_path + '/%s.png' % csv_name[index])
            # plt.savefig(plt_save_path + '/%s.png' % 'ex')

            plt.close()

#각 case_run의 공구별 데이터 개수
def data_num(path, save_path):
    #
    # 데이터 상위 폴더로 경로 설정

    os.chdir(path)

    path = path + '\*'
    folder_list = glob.glob(path)  # 폴더 리스트

    csv_file = []

    for i in range(len(folder_list)):
        folder_path = folder_list[i] + '\*'
        # if glob.glob(folder_path).endswith('.csv'):
        csv_file.append(glob.glob(folder_path))  # 각 폴더 별 csv파일 불러오기


    for i in range(len(csv_file)):

        data_num = []

        for j in range(len(csv_file[i])):

            csv_path = csv_file[i][j]

            if csv_path.endswith('.csv'):
                f = open(csv_path, encoding='utf8')
                reader = csv.reader(f)

                csv_list = []

                for read in reader:
                    csv_list.append(read)
                f.close()

                log_df = pd.DataFrame(csv_list)
                num = log_df.shape[0]
                # log_df = log_df.iloc[1:, [14, 29, 33, 36]] #각각 spindle load ,C1, A1, A2

                csv_name = '공구별_데이터갯수.csv'
                # csv_name = os.listdir(folder_list[0])[0]

                folder_path = folder_list[i].split('\\')
                folder_path = folder_path[-1]
                folder_path = os.path.join(save_path, folder_path)

                if not os.path.exists(folder_path):
                    os.mkdir(folder_path)

                data_num.append(num)

        data_num = np.array(data_num)
        data_num = pd.DataFrame(data_num)
        data_num.to_csv(os.path.join(folder_path, csv_name), index=False, header=False)


# C1,A1,A2만 있을 때
def signal_plt_2(load_path, plt_path,signal_type):
    os.chdir(load_path)

    path = load_path + '\*'
    load_path = glob.glob(load_path)  # 폴더 리스트

    folder_list = []

    for i in range(len(load_path)):
        folder_path = load_path[i] + '\*'
        # if glob.glob(folder_path).endswith('.csv'):
        folder_list.append(glob.glob(folder_path))  # file에 각 폴더 별 csv파일 불러오기


    for i in range(len(folder_list[0])):

        csv_path = folder_list[0][i] + '/*'
        csv_list = glob.glob((csv_path))

        data = []
        csv_name = []

        for j in range(len(csv_list)):
            if csv_list[j].endswith('.csv'):  # 해당 폴더의 확장자가 csv일 경우에만 불러오기, endswith()=끝부분 조건

                id = os.path.splitext(csv_list[j])[0]
                # id = os.path.splitext(csv_list[0])[0]

                id_1 = id.split('\\')[-1]

                # 해당 폴더의 모든 csv 파일을 data에 저장
                df = pd.read_csv(csv_list[j], encoding='cp949')
                # df = pd.read_csv(csv_list[0], encoding='cp949')

                # vibration & acoustic data만을 가져옴


                # csv 파일에 따라 raw 위치 맞추기
                if signal_type == 'spindle_load' :
                    df_1 = df.iloc[:, 0:1]  # df.iloc = dataframe 인덱싱

                if signal_type == 'C1' :
                    df_1 = df.iloc[:, 1:2]  # df.iloc = dataframe 인덱싱

                if signal_type == 'A1':
                    df_1 = df.iloc[:, 2:3]  # df.iloc = dataframe 인덱싱

                if signal_type == 'A2':
                    df_1 = df.iloc[:, 3:4]  # df.iloc = dataframe 인덱싱

                data.append(df_1)
                csv_name.append(id_1)

        '# plot and save'

        # save path 설정
        os.chdir(plt_path)  # os.chdir(변경할 경로) 경로를 입력하세요
        case_run_path = folder_list[0][i].split('\\')
        case_run_path = case_run_path[-1]  #case_run 타입별

        plt_save_path = os.path.join(plt_path,case_run_path)

        if not os.path.exists(plt_save_path):
            os.mkdir(plt_save_path)

        for index in range(len(data)):

            signal = data[index] # index
            # signal = signal[:]  # spindle load가 시작 앞,뒤로 값이 높기 때문에 3칸씩 제외

            fig = plt.figure(dpi=100, figsize=(24,12))

            plt.plot(signal, linewidth=1)

            plt.title(csv_name[index])
            # plt.xlabel('time')
            # plt.ylabel('Amplitude')
            # plt.legend(labels=['vibration'], loc='best')
            plt.ioff()
            plt.savefig(plt_save_path + '/%s.png' % csv_name[index])
            # plt.savefig(plt_save_path + '/%s.png' % 'ex')

            plt.close()

signal_plt(raw_path,plt_save_parent_path,'A2')




