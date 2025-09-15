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

        self.aug_1 = aug_1.reshape(-1,1,10240,1)
        self.aug_1 = torch.FloatTensor(self.aug_1)         # FloatTensor = 32비트의 부동 소수점 꼴의 텐서 자료형

        self.aug_2 = aug_2.reshape(-1,1,10240,1)
        self.aug_2 = torch.FloatTensor(self.aug_2)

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


#for imbalance
def Data_sampling(ratio,data_path, mj_num, s_mi_num, w_mi_num):
    Tr_Te_ratio = ratio  # Train/Test ratio

    #  Data sampling ===================================================================================================

    # 저장해놓은 npy 이름과 동일하게 클래스 이름 지정
    Major_x, Major_y = Data_load(data_path, 'Major_x', 'Major_y')
    Major_x, Major_y = Major_x[:mj_num], Major_y[:mj_num]

    SB_x, SB_y = Data_load(data_path, 'SB_x', 'SB_y')
    SB_x, SB_y = SB_x[:s_mi_num], SB_y[:s_mi_num]

    SI_x, SI_y = Data_load(data_path, 'SI_x', 'SI_y')
    SI_x, SI_y = SI_x[:s_mi_num], SI_y[:s_mi_num]

    SO_x, SO_y = Data_load(data_path, 'SO_x', 'SO_y')
    SO_x, SO_y = SO_x[:s_mi_num], SO_y[:s_mi_num]

    WB_x, WB_y = Data_load(data_path, 'WB_x', 'WB_y')
    WB_x, WB_y = WB_x[:w_mi_num], WB_y[:w_mi_num]

    WI_x, WI_y = Data_load(data_path, 'WI_x', 'WI_y')
    WI_x, WI_y  = WI_x[:w_mi_num], WI_y[:w_mi_num]

    WO_x, WO_y = Data_load(data_path, 'WO_x', 'WO_y')
    WO_x, WO_y = WO_x[:w_mi_num], WO_y[:w_mi_num]

    # Train set =======================================================================================================

    mj_tr_size = int((len(Major_x) / 10) * Tr_Te_ratio)
    s_mi_tr_size = int((len(SB_x) / 10) * Tr_Te_ratio)
    w_mi_tr_size = int((len(WB_x) / 10) * Tr_Te_ratio)

    Tr_mj_x, Tr_mj_y = Major_x[:mj_tr_size], Major_y[:mj_tr_size]

    Tr_sb_x, Tr_sb_y = SB_x[:s_mi_tr_size], SB_y[:s_mi_tr_size]
    Tr_si_x, Tr_si_y = SI_x[:s_mi_tr_size], SI_y[:s_mi_tr_size]
    Tr_so_x, Tr_so_y = SO_x[:s_mi_tr_size], SO_y[:s_mi_tr_size]

    Tr_wb_x, Tr_wb_y = WB_x[:w_mi_tr_size], WB_y[:w_mi_tr_size]
    Tr_wi_x, Tr_wi_y = WI_x[:w_mi_tr_size], WI_y[:w_mi_tr_size]
    Tr_wo_x, Tr_wo_y = WO_x[:w_mi_tr_size], WO_y[:w_mi_tr_size]

    Tr_s_x, Tr_s_y = np.concatenate([Tr_sb_x,Tr_si_x,Tr_so_x]), np.concatenate([Tr_sb_y,Tr_si_y,Tr_so_y])
    Tr_w_x, Tr_w_y = np.concatenate([Tr_wb_x,Tr_wi_x,Tr_wo_x]), np.concatenate([Tr_wb_y,Tr_wi_y,Tr_wo_y])

    Tr_x = [Tr_mj_x,Tr_s_x,Tr_w_x]  # Dataset을 [정상, 강한 이상, 약한 이상]으로 구성
    Tr_y = [Tr_mj_y,Tr_s_y,Tr_w_y]

    # Test set =========================================================================================================
    Te_mj_x, Te_mj_y = Major_x[mj_tr_size:], Major_y[mj_tr_size:]

    Te_sb_x, Te_sb_y = SB_x[s_mi_tr_size:], SB_y[s_mi_tr_size:]
    Te_si_x, Te_si_y = SI_x[s_mi_tr_size:], SI_y[s_mi_tr_size:]
    Te_so_x, Te_so_y = SO_x[s_mi_tr_size:], SO_y[s_mi_tr_size:]

    Te_wb_x, Te_wb_y = WB_x[w_mi_tr_size:], WB_y[w_mi_tr_size:]
    Te_wi_x, Te_wi_y = WI_x[w_mi_tr_size:], WI_y[w_mi_tr_size:]
    Te_wo_x, Te_wo_y = WO_x[w_mi_tr_size:], WO_y[w_mi_tr_size:]

    Te_s_x, Te_s_y = np.concatenate([Te_sb_x,Te_si_x,Te_so_x]), np.concatenate([Te_sb_y,Te_si_y,Te_so_y])
    Te_w_x, Te_w_y = np.concatenate([Te_wb_x,Te_wi_x,Te_wo_x]), np.concatenate([Te_wb_y,Te_wi_y,Te_wo_y])

    Te_x = np.concatenate([Te_mj_x,Te_s_x,Te_w_x]) # Dataset을 [정상, 강한 이상, 약한 이상]으로 구성
    Te_y = np.concatenate([Te_mj_y,Te_s_y,Te_w_y])

    return Tr_x, Tr_y, Te_x, Te_y

#for simclr train
def Augmentation(*raw_signals, std_ratio):

    '각 signal에서 2개씩 augmentation(query,key) '
    query = []
    key = []

    noise_signals = []
    smoothing_signals = []

    for idx, raw_signal in enumerate(raw_signals):

        for sig_idx in range(len(raw_signal)):

            # 원본 데이터
            raw_sig = raw_signal[sig_idx]

            # 가우시안 노이즈 추가한 데이터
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
            smoothing_signals.append(signal_smoothing)

        key = np.array(noise_signals)
        query = np.array(smoothing_signals)

    return query, key







if __name__ == "__main__":
    data_path = 'D:\\Data\\signal_data\\array\\normalization\\10240'

    Tr_x,Tr_y,Te_x,Te_y = Data_sampling(7,100,50,50)
    aug_1, aug_2 = Augmentation(Tr_x[0], Tr_x[1], Tr_x[2],std_ratio=0.3)

    trainset = Custom_data(aug_1, aug_2)
    trainloader = DataLoader(trainset, batch_size=32, shuffle=True)


if __name__ == "__main__":
    data_path = 'D:\\Data\\signal_data\\array\\normalization\\10240'

    path_x = os.path.join(data_path)
    x = np.load(path_x, allow_pickle=True)

    file_list = os.listdir(data_path)

    file_name = []
    for file in file_list:
        if file.count('.') == 1:
            name = file.split('.')[0]
            file_name.append(name)
        else:
            for k in range(len(file)-1,0,-1):
                if file[k] == '.':
                    file_name.append(file[:k])
                    break

    Major_x, Major_y = Data_load(data_path, 'Major_x', 'Major_y')

    a, b = Data_load(data_path, f'{file_name[0]}', f'{file_name[1]}')

    for i in range(len(file_name)):
        locals()[f'{file_name[0]}', f'{file_name[1]}'] = Data_load(data_path, f'{file_name[0]}', f'{file_name[1]}')