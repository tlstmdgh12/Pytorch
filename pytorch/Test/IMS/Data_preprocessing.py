import numpy as np
import pandas as pd
import os
from sklearn.preprocessing import MinMaxScaler

def Data_save(start,end,sig_len,channel,label,file_name,label_name):

    # data 이름 list로 저장
    data_list = os.listdir('C:\\Users\\com\\Desktop\\IMS\\IMS dataset\\raw_data\\1st\\1st_test')

    data_name = []

    for data in data_list:
        if data.count('.') == 1:
            name = data.split('.')[0]
            data_name.append(name)
        else:
            for k in range(len(data) - 1, 0, -1):
                if data[k] == '.':
                    data_name.append(data[:k])
                    break

    # data 저장
    start_ = data_list.index(start)
    end_ = data_list.index(end)

    sum_data = []

    for i in range(start_,start_+1):
        data_ = np.genfromtxt(f'C:\\Users\\com\\Desktop\\IMS\\IMS dataset\\raw_data\\1st\\1st_test\\{data_list[i]}')
        sum_data.append(data_[:,channel])
        print(i)

    sum_data = np.array(sum_data)
    sum_data = sum_data.reshape(-1,sig_len)

    # sample 단위로 정규화
    scaler = MinMaxScaler()

    sum_data = sum_data.reshape(len(sum_data),-1,1)

    for i in range(len(sum_data)):
        sum_data[i] = scaler.fit_transform(sum_data[i])

    sum_data = sum_data.reshape(len(sum_data),-1)

    y = np.full((len(sum_data),),label)

    np.save(f'C:\\Users\\com\\Desktop\\IMS\\IMS dataset\\10240\\Not_Normalize\\{file_name}\\{label_name}_x',sum_data)
    np.save(f'C:\\Users\\com\\Desktop\\IMS\\IMS dataset\\10240\\Not_Normalize\\{file_name}\\{label_name}_y',y)

    print('end')

Data_save('2003.10.22.13.09.13','2003.11.21.23.56.56',10240, 0, 0,'N','N')   # 정상 + 이상 의심
# Data_save('2003.11.08.12.21.44','2003.11.19.21.06.07',10240, 0, 0,'N','N')   #완벽한 정상
# Data_save('2003.11.22.17.46.56','2003.11.25.23.39.56',10240, 5 ,1,'Fault','I')
# Data_save('2003.11.22.17.46.56','2003.11.25.23.39.56',10240, 7, 2,'Fault','B')
Data_save('2004.04.12.14.51.57','2004.04.14.02.41.57',10240, 3, 3,'Fault','O')

print('끝')

x = np.load('C:\\Users\\com\\Desktop\\IMS\\IMS dataset\\10240\\Not_Normalize\\N\\N_x.npy')
# y = np.load('C:\\Users\\com\\Desktop\\IMS\\IMS dataset\\10240\\Not_Normalize\\N\\N_y.npy')

