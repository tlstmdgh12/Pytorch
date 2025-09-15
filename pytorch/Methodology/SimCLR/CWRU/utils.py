import os.path
import numpy as np
import torch
from scipy.signal import savgol_filter
from torch.utils.data import Dataset,DataLoader

"""
Dataset 전처리 및 plot 관련
"""

class Custom_data(Dataset):
    def __init__(self,aug_1,aug_2):
        self.x_len = aug_1.shape[0]

        self.aug_1 = aug_1.reshape(-1,1,1024,1)
        self.aug_1 = torch.FloatTensor(self.aug_1)         # FloatTensor = 32비트의 부동 소수점 꼴의 텐서 자료형

        self.aug_2 = aug_2.reshape(-1,1,1024,1)
        self.aug_2 = torch.FloatTensor(self.aug_2)         # FloatTensor = 32비트의 부동 소수점 꼴의 텐서 자료형

    def __getitem__(self, index):
        x_ =  [self.aug_1[index], self.aug_2[index]]
        return x_

    def __len__(self):
        return self.x_len

def Data_load(data_path,x_data,y_data):
    path_x = os.path.join(data_path, x_data +'.npy')
    path_y = os.path.join(data_path, y_data +'.npy')

    x = np.load(path_x, allow_pickle=True)
    y = np.load(path_y, allow_pickle=True)

    np.random.seed(42)
    np.random.shuffle(x)

    x = x[:]
    y = y[:]

    return x,y

def Data_sampling(normal_path, fault_path, x, y, imbal_ratio, Tr_Te_ratio):

    N_x, N_y = Data_load(normal_path, 'N_x', 'N_y')

    for i in range(len(x)):
        locals()[f'{x[i]}'], locals()[f'{y[i]}'] = Data_load(fault_path, f'{x[i]}', f'{y[i]}')

    # Tr, Te, imbal ratio 설정 =========================
    mj_tr_size = int((len(N_x) / 10) * Tr_Te_ratio)

    mi_sample_size = int(len(N_x) * imbal_ratio)
    mi_tr_size = int((mi_sample_size / 10) * Tr_Te_ratio)
    mi_te_size = mi_sample_size - mi_tr_size

    # Tr data ===========================================
    Tr_N_x, Tr_N_y = N_x[:mj_tr_size], N_y[:mj_tr_size]

    sum_tr_mi_x = []
    sum_tr_mi_y = []

    for i in range(len(x)):
        locals()[f'tr_mi_{x[i]}'], locals()[f'tr_mi_{y[i]}'] = locals()[f'{x[i]}'][:mi_tr_size], locals()[f'{y[i]}'][
                                                                                                 :mi_tr_size]
        sum_tr_mi_x.append(locals()[f'tr_mi_{x[i]}']), sum_tr_mi_y.append(locals()[f'tr_mi_{y[i]}'])

    sum_tr_mi_x = np.vstack(sum_tr_mi_x)
    sum_tr_mi_y = np.concatenate(sum_tr_mi_y)

    # Te data ===========================================
    Te_N_x, Te_N_y = N_x[mj_tr_size:], N_y[mj_tr_size:]

    sum_te_mi_x = []
    sum_te_mi_y = []

    for i in range(len(x)):
        locals()[f'te_mi_{x[i]}'], locals()[f'te_mi_{y[i]}'] = locals()[f'{x[i]}'][mi_tr_size:mi_tr_size + mi_te_size] \
            , locals()[f'{y[i]}'][mi_tr_size:mi_tr_size + mi_te_size]

        sum_te_mi_x.append(locals()[f'te_mi_{x[i]}']), sum_te_mi_y.append(locals()[f'te_mi_{y[i]}'])

    sum_te_mi_x = np.vstack(sum_te_mi_x)
    sum_te_mi_y = np.concatenate(sum_te_mi_y)

    Tr_x, Tr_y = np.concatenate([Tr_N_x, sum_tr_mi_x]), np.concatenate([Tr_N_y, sum_tr_mi_y])
    Te_x, Te_y = np.concatenate([Te_N_x, sum_te_mi_x]), np.concatenate([Te_N_y, sum_te_mi_y])

    return Tr_x, Tr_y, Te_x, Te_y

def Augmentation(raw_signal, std_ratio):

    '각 signal에서 2개씩 augmentation(query,key) '
    query = []
    key = []

    noise_signals = []
    smoothing_singals = []

    for sig_idx in range(len(raw_signal)):

        # 원본 데이터
        raw_sig = raw_signal[sig_idx]

        # 1-가우시안 노이즈 추가한 데이터
        std = std_ratio

        signal_len = len(raw_sig)
        signal_noise = np.zeros(signal_len, dtype=np.float)

        for i in range(signal_len):
            make_noise = np.random.randn()
            set_noise = std * make_noise

            signal_noise[i] = raw_sig[i] + set_noise

        # 2-원본에서 스무딩한 데이터
        signal_smoothing = savgol_filter(raw_sig, 5, 3)   # saval_filter(sig, windw_len, 다항식 차수)
                                                          # 다항식 차수란 스무딩 시 사용하는 다항 회귀모델의 차수를 의미
        # 1,2를 각각 append
        noise_signals.append(signal_noise)
        smoothing_singals.append(signal_smoothing)

    key = np.array(noise_signals)
    query = np.array(smoothing_singals)

    return query, key



