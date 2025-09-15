import os
import sys
import pandas as pd
import warnings
import numpy as np
import random
import gc
from sklearn.preprocessing import (StandardScaler, Normalizer, MinMaxScaler, MaxAbsScaler)


# df_len = 64
# data_dir = 'C:\\Users\\com\\Desktop\\SKADA_hack'
# csv_name = 'train.csv'

def read_csv(data_dir,csv_name):

    train_df = pd.read_csv(os.path.join(data_dir, csv_name), index_col='Serial Number')

    train_df['TIMESTAMP'] = pd.to_datetime(train_df['TIMESTAMP'])
    train_df['TIMESTAMP'] = train_df['TIMESTAMP'].map(lambda t: t.strftime('%Y-%m-%d %H:%M'))

    # 컬럼 키 추출
    serial_key = list(train_df.columns)[0]
    feature_keys = list(train_df.columns)[2:-1]

    return train_df, serial_key, feature_keys
def scaling(x_data,feature_keys,df_len,scaler_):

    # scaling
    x_data.drop(columns='X1', inplace=True)
    scaler = scaler_

    x_data[feature_keys] = scaler.fit_transform(x_data[feature_keys])

    # time window 기준으로 정렬
    data_by_serial = [group[1] for group in x_data.groupby(x_data.index)]
    data_by_serial = [group.sort_values('TIMESTAMP') for group in data_by_serial]
    data_by_serial = [x.drop(columns='TIMESTAMP') for x in data_by_serial]

    # list 안의 df 길이 통일
    adjusted_data = []

    for df in data_by_serial:
        if len(df) > df_len:
            adjusted_data.append(df[:df_len])
        else:
            adjusted_data.append(df.append([df.iloc[-1]] * (df_len - len(df))))

    return adjusted_data


# train_df, serial_key, feature_keys = read_csv(data_dir,csv_name)
# train_x = train_df.drop(columns='Y')
# adjust_tr_x = scaling(train_x,df_len)
# np_adjust_tr_x = np.array(adjust_tr_x, dtype=np.float32).reshape(-1, df_len, 17) # (샘플 개수, signal_len, channel)
#
# train_y = pd.read_csv(os.path.join(data_dir, "train_y.csv"), index_col='Serial Number')
# np_adjust_tr_y = np.array(train_y, dtype=np.int64).reshape(-1,)