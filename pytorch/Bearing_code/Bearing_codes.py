import pandas as pd
import numpy as np
import os,glob
import os.path
import matplotlib.pyplot as plt

def input_(name):
    print(f'{name}')

input_('안녕')


'베어링 관련 코드 정리 ===================================================================================================='

#=======================================================================================================================

"""args for 상위 디렉토리"""

args = {}
args['raw_path'] = 'C:/Users/com/Desktop/600RPM_비교/Bearing_raw_data/6207/WO/600'         # raw_data의 signal_type 상위 디렉토리까지 입력
args['save_data_path'] = 'C:/Users/com/Desktop/600RPM_비교/data/WO'  # save_data의 signal_type 상위 디렉토리까지 입력
args['load_path'] = 'C:/Users/com/Desktop/600RPM_비교/data/SI'      # load할 data의 signal_type 상위 디렉토리까지 입력
args['save_stat_path'] = 'C:/Users/com/Desktop/600RPM_비교/plot/N/10/0.1'    # save_stat의 signal_type 상위 디렉토리까지 입력
args['save_plot_path'] = 'C:/Users/com/Desktop/600RPM_비교/plot/SI/100'      # save_plot의 signal_type 상위 디렉토리까지 입력

#=======================================================================================================================



class Bearing_codes:

    '#args에 path 입력한 후 전처리, plot, 통계량 등 작업 수행'
    def __init__(self,args):       # __init__ : 인스턴스를 만들때 호출되는 메서드
        self.raw_path = args['raw_path']
        self.load_path = args['load_path']
        self.save_stat_path = args['save_stat_path']
        self.save_plot_path = args['save_plot_path']
        self.save_data_path = args['save_data_path']


    def Data_processing(self, raw_signal_type, save_signal_type, cut_point, total_size, unit=10240, statistics=False):
        self.raw_signal_type = raw_signal_type
        self.save_signal_type = save_signal_type
        self.cut_point = cut_point     # 읽기 시작하는 시점
        self.total_size = total_size

        # Load raw data
        os.chdir(self.raw_path)
        PATH = os.getcwd()
        raw_path_2 = os.path.join(PATH,self.raw_signal_type)

        csv_files = [f for f in os.listdir(raw_path_2) if f.endswith(".csv")]

        df_list = []

        for csv in csv_files:
            df_list.append(pd.read_csv(filepath_or_buffer=raw_path_2 + '\\' + csv, encoding='cp949',
                                       skiprows=unit * self.cut_point, nrows=unit * self.total_size, sep='\t', usecols=[1, 2],
                                       header=0, names=['vibration', 'acoustic']))

        # make directory
        os.chdir(self.save_data_path)
        PATH = os.getcwd()
        save_path_2 = os.path.join(PATH, self.save_signal_type)

        os.makedirs(save_path_2, exist_ok=True)

        # save data
        csv_id = [f for f in os.listdir(raw_path_2) if f.endswith(".csv")]

        for df_idx, df in enumerate(df_list):
            df.to_csv(save_path_2 + '\\' + save_path_2.split('\\')[-1] + f"_{csv_id[df_idx][-14:-4]}.csv")

        print('Save_data_finish')

    # Load, Save 모두 마지막 하위 디렉토리( = signal_type 폴더)이름 입력
    def Signal_Statistical(self, load_signal_type, save_signal_type, **kwargs):

        ## data loading ----------------------------------------------------------------------------------------------------

        self.load_signal_type = load_signal_type
        self.save_signal_type = save_signal_type
        self.kwargs = kwargs

        os.chdir(self.load_path)  # os.chdir = 변경할 경로 입력
        path = os.getcwd()
        load_data_path = os.path.join(path,  self.load_signal_type)

        path_1 = load_data_path + '/*'  # 파일 경로 설정-> 폴더 안의 파일을 가져오기 위해서 '/*' 추가

        file_list = glob.glob(path_1)  # glob모듈의 glob은 제시한 조건에 맞는 파일명을 리스트 형식으로 반환
        data = []
        file_name = []

        ## Calculation Stat -------------------------------------------------------------------------------------------------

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
        signal = self.kwargs['signal']
        # 정상 신호 유형인지, 이상 신호 유형인지
        signal_type = self.kwargs['signal_type']

        # Vibration인지 Acoustic 신호를 사용할 것 인지 정하는 부분

        if signal == 'vibration':
            n = 0

        else:
            n = 1

        a = np.zeros([len(data), 6])

        for i in range(len(data)):
            # 선택된 signal
            n_vib = np.array(data[i].iloc[:, n:n + 1])
            for j in range(6):
                a[i][0] = np.min(n_vib)
                a[i][1] = np.max(n_vib)
                a[i][2] = np.mean(n_vib)
                a[i][3] = np.median(n_vib)
                a[i][4] = np.var(n_vib)
                a[i][5] = np.std(n_vib)

        df = np.column_stack([file_name, a])
        df = pd.DataFrame(df)
        df.columns = ['id', 'min', 'max', 'mean', 'median', 'var', 'std']
        df.set_index('id', inplace=True)

        # save path 설정
        os.chdir(self.save_stat_path)  # os.chdir(변경할 경로) 경로를 입력하세요
        save_path = os.getcwd()
        save_path_2 = os.path.join(save_path, self.save_signal_type)

        # csv 저장 경로
        df.to_csv(save_path_2 + '\\' +str(signal) + '_' + str(signal_type) + '.csv')

        print('Stat_Finish')


    # Load, Save 모두 마지막 하위 디렉토리( = signal_type 폴더)이름 입력
    def Signal_plot(self,load_signal_type, save_signal_type, start_time, end_time):

        self.load_signal_type = load_signal_type
        self.save_signal_type = save_signal_type
        self.start_time = start_time
        self.end_time = end_time

        ## Data loading ----------------------------------------------------------------------------------------------------

        os.chdir(self.load_path)  # os.chdir = 변경할 경로 입력,
        path = os.getcwd()
        load_data_path = os.path.join(path, self.load_signal_type)

        path_1 = load_data_path + '/*'  # 파일 경로 설정-> 폴더 안의 파일을 가져오기 위해서 '/*' 추가

        file_list = glob.glob(path_1)  # glob모듈의 glob은 제시한 조건에 맞는 파일명을 리스트 형식으로 반환

        data = []
        file_name = []

        for i in range(len(file_list)):
            if file_list[i].endswith('.csv'):  # 해당 폴더의 확장자가 csv일 경우에만 불러오기, endswith()=끝부분 조건

                id = file_list[i].split('\\')
                id_2 = id[-1].split('.csv')
                id_3 = id_2[0]

                # 고유번호 슬라이싱 (앞에서 진행시 바뀌는 부분이 존재함)
                # id = file_list[i][-20:-4]
                # id = file_list[i][:-4]

                # 해당 폴더의 모든 csv 파일을 data에 저장
                df = pd.read_csv(file_list[i], encoding='cp949')


                # vibration & acoustic data만을 가져옴
                df_1 = df.iloc[:, 1:2]  # df.iloc = dataframe 인덱싱

                data.append(df_1)
                file_name.append(id_3)

        ## Data plot and save ----------------------------------------------------------------------------------------------

        # make directory
        os.chdir(self.save_plot_path)
        PATH = os.getcwd()
        save_path = os.path.join(PATH, self.save_signal_type)

        os.makedirs(save_path, exist_ok=True)

        # data plot 및 save
        for df_index, df_value in enumerate(data):  # for a,b in enumerate(): a=index, b=value
            data_timestep = df_value[int(self.start_time * 8192): int(self.end_time * 8192)]  # data timstep 설정

            fig = plt.figure(dpi=100, figsize=(24, 12))

            #  subplot_vibration=fig.add_subplot(2,1,1)                             # subplot(nrows, ncols, index)
            plt.plot(data_timestep.index, data_timestep.vibration, linewidth=1)  # plt.plot(x축,y축, ~option)
            plt.title(file_name[df_index])
            plt.xlabel('time')
            plt.ylabel('Amplitude')
            plt.legend(labels=['vibration'], loc='best')

            plt.ioff()
            plt.savefig(save_path + '/%s.png' % file_name[df_index])
            plt.close()

        print('Plot_finish')


if __name__ == '__main__':

    '# 코드 실행'
    bearings = Bearing_codes(args)

    # bearings.Signal_Statistical('7_N','ex',signal ='vibration', signal_type = 'N')

    # bearings.Data_processing('100', '100', cut_point=10, total_size=120,unit=8192, statistics=False)

    '#1 amplifier => 10 ============================================================================'

    '초반'
    bearings.Signal_plot(load_signal_type='10',save_signal_type='0.1',start_time=10,end_time=10.1)
    bearings.Signal_plot(load_signal_type='10',save_signal_type='1',start_time=10,end_time=11)
    bearings.Signal_plot(load_signal_type='10',save_signal_type='10',start_time=10,end_time=20)


    '후반'
    bearings.Signal_plot(load_signal_type='10',save_signal_type='0.1',start_time=109.9,end_time=110)
    bearings.Signal_plot(load_signal_type='10',save_signal_type='1',start_time=109,end_time=110)
    bearings.Signal_plot(load_signal_type='10',save_signal_type='10',start_time=100,end_time=110)



    '#2 amplifier => 100 ============================================================================'


    '초반'
    bearings.Signal_plot(load_signal_type='100',save_signal_type='0.1',start_time=10,end_time=10.1)
    bearings.Signal_plot(load_signal_type='100',save_signal_type='1',start_time=10,end_time=11)
    bearings.Signal_plot(load_signal_type='100',save_signal_type='10',start_time=10,end_time=20)


    '후반'
    bearings.Signal_plot(load_signal_type='100',save_signal_type='0.1',start_time=109.9,end_time=110)
    bearings.Signal_plot(load_signal_type='100',save_signal_type='1',start_time=109,end_time=110)
    bearings.Signal_plot(load_signal_type='100',save_signal_type='10',start_time=100,end_time=110)
