import pandas as pd
import numpy as np
import os
import glob

##########################################################################################
"""args for path"""

args = {}
args['load_path'] = 'D:/Data/signal_data/csv/original/2022/6207'  # signal_type 상위 디렉토리까지 입력
args['save_path'] = 'D:/Data/signal_statistical/2022'   # signal_type 상위 디렉토리까지 입력

###########################################################################################

# load,save 각각 마지막 하위 디렉토리만 입력
def Signal_Statistical(load_signal_type, save_signal_type, **kwargs):

    ## data loading ----------------------------------------------------------------------------------------------------

    os.chdir(args['load_path'])  # os.chdir = 변경할 경로 입력,
    path = os.getcwd()
    load_data_path = os.path.join(path, load_signal_type)

    path_1 = load_data_path + '/*'  # 파일 경로 설정-> 폴더 안의 파일을 가져오기 위해서 '/*' 추가

    file_list = glob.glob(path_1)  # glob모듈의 glob은 제시한 조건에 맞는 파일명을 리스트 형식으로 반환

    data = []
    file_name = []

    ##Calculation Stat -------------------------------------------------------------------------------------------------

    for i in range(len(file_list)):
        if file_list[i].endswith('.csv'):  # 해당 폴더의 모든 확장자가 csv일 경우에만 불러오기

            # 고유번호 슬라이싱 (앞에서 진행시 바뀌는 부분이 존재함)
            id = file_list[i][-14:-4]

            # 해당 폴더의 모든 csv 파일을 data에 저장
            df = pd.read_csv(file_list[i])
            # vibration & acoustic data만을 가져옴
            df_1 = df.iloc[:, -2:]

            data.append(df_1)
            file_name.append(id)

    # 진동 신호인지 음향 신호인지
    signal = kwargs['signal']
    # 정상 신호 유형인지, 이상 신호 유형인지
    signal_type = kwargs['signal_type']

    # Vibration인지 Acoustic 신호를 사용할 것 인지 정하는 부분

    if signal == 'vibration':
        n = 0

    else:
        n = 1

    a = np.zeros([len(data),6])

    for i in range(len(data)):
        # 선택된 signal
        n_vib = np.array(data[i].iloc[:, n:n+1])
        for j in range(6):
            a[i][0] = np.min(n_vib)
            a[i][1] = np.max(n_vib)
            a[i][2] = np.mean(n_vib)
            a[i][3] = np.median(n_vib)
            a[i][4] = np.var(n_vib)
            a[i][5] = np.std(n_vib)

    df = np.column_stack([file_name, a])
    df = pd.DataFrame(df)
    df.columns = ['id','min', 'max', 'mean', 'median', 'var', 'std']
    df.set_index('id', inplace = True)

    # save path 설정
    os.chdir(args['save_path'])  # os.chdir(변경할 경로) 경로를 입력하세요
    save_path = os.getcwd()
    save_path_2 = os.path.join(save_path, save_signal_type)

    # csv 저장 경로
    df.to_csv(str(signal) + '_' + str(signal_type) +'.csv')

    print('Finish')


Signal_Statistical('7_N_0','7_N_0',signal ='vibration', signal_type = '7_N_0' )
Signal_Statistical('7_WI_1','7_WI_1',signal ='vibration', signal_type = '7_WI_1' )
Signal_Statistical('7_WB_1','7_WB_1',signal ='vibration', signal_type = '7_WB_1' )
Signal_Statistical('7_WO_1','7_WO_1',signal ='vibration', signal_type = '7_WO_1' )



print('전부 끝')








