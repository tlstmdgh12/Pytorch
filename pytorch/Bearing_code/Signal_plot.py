import pandas as pd
import matplotlib.pyplot as plt
import os, glob
import os.path

##########################################################################################
"""args for path"""

args = {}
args['load_path'] = 'D:/Data/signal_data/csv/original'  # signal_type의 상위 디렉토리까지 입력
args['save_path'] = 'D:/Data/signal_data/plot'          # signal_type의 상위 디렉토리까지 입력

###########################################################################################

# load,save 각각 마지막 하위 디렉토리만 입력
def Signal_plot(load_signal_type,save_signal_type,start_time, end_time):

    ## Data loading ----------------------------------------------------------------------------------------------------

    os.chdir(args['load_path'])  # os.chdir = 변경할 경로 입력,
    path = os.getcwd()
    load_data_path = os.path.join(path,load_signal_type)

    path_1 = load_data_path + '/*'  # 파일 경로 설정-> 폴더 안의 파일을 가져오기 위해서 '/*' 추가

    file_list = glob.glob(path_1)  # glob모듈의 glob은 제시한 조건에 맞는 파일명을 리스트 형식으로 반환

    data = []
    file_name = []

    for i in range(len(file_list)):
        if file_list[i].endswith('.csv'):  # 해당 폴더의 확장자가 csv일 경우에만 불러오기, endswith()=끝부분 조건

            # 고유번호 슬라이싱 (앞에서 진행시 바뀌는 부분이 존재함)
            id = file_list[i][-20:-4]

            # 해당 폴더의 모든 csv 파일을 data에 저장
            df = pd.read_csv(file_list[i], encoding='cp949')

            # vibration & acoustic data만을 가져옴
            df_1 = df.iloc[:, 1:2]  # df.iloc = dataframe 인덱싱

            data.append(df_1)
            file_name.append(id)

    ## Data plot and save ----------------------------------------------------------------------------------------------

    # save path 설정
    os.chdir(args['save_path'])  # os.chdir(변경할 경로) 경로를 입력하세요
    save_path= os.getcwd()
    save_path_2 = os.path.join(save_path,save_signal_type)

    # data plot 및 save
    for df_index, df_value in enumerate(data):  # for a,b in enumerate(): a=index, b=value
        data_timestep = df_value[int(start_time * 10240) : int(end_time * 10240)]  # data timstep 설정

        fig = plt.figure(dpi=100, figsize=(24, 12))

        #  subplot_vibration=fig.add_subplot(2,1,1)                             # subplot(nrows, ncols, index)
        plt.plot(data_timestep.index, data_timestep.vibration, linewidth=1)     # plt.plot(x축,y축, ~option)
        plt.title(file_name[df_index])
        plt.xlabel('time')
        plt.ylabel('Amplitude')
        plt.legend(labels=['vibration'], loc='best')

        plt.ioff()
        plt.savefig(save_path_2 + '/%s.png' % file_name[df_index])
        plt.close()

    print('finish')

if __name__=='__main__':
    Signal_plot('7_SB','ex', 9.95, 10)



#########################




