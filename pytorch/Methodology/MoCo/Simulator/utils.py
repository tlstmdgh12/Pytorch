import os.path
import numpy as np
import torch
import tqdm
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from scipy.signal import savgol_filter
from torch.utils.data import Dataset,DataLoader

"""
Dataset 전처리 및 plot 관련
"""
class plt_custom_data(Dataset):
    def __init__(self,x,y):
        self.x = torch.FloatTensor(x)         # FloatTensor = 32비트의 부동 소수점 꼴의 텐서 자료형
        self.x = self.x.reshape(-1,1,10240,1)

        self.y = y
        self.len = self.y.shape[0]

    def __getitem__(self, index):

        return self.x[index], self.y[index]

    def __len__(self):
        return self.len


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

# for imbalance
def Data_sampling(ratio, data_path, mj_num, s_mi_num, w_mi_num):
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

#for MoCo train
def Augmentation(*raw_signals, std_ratio):

    '각 signal에서 2개씩 augmentation(query,key) '
    query = []
    key = []

    noise_signals = []
    smoothing_singals = []

    for idx, raw_signal in enumerate(raw_signals):

        for sig_idx in range(len(raw_signal)):

            # 원본 데이터
            raw_sig = raw_signal[sig_idx]

            # 1가우시안(정규)분포 노이즈 추가한 데이터
            std = std_ratio

            signal_len = len(raw_sig)
            signal_noise = np.zeros(signal_len, dtype=np.float)

            for i in range(signal_len):
                make_noise = np.random.randn() # 가우시안 분포를 따르는 난수 생성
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

# Latent figure 확인
def show(test_set, targets, ret):
    target_ids = range(len(set(targets)))

    colors = ['r', 'g', 'b', 'c', 'm', 'y', 'k']

    plt.figure(figsize=(12, 10),dpi=200)

    ax = plt.subplot(aspect='equal')
    for label in set(targets):
        idx = np.where(np.array(targets) == label)[0]
        plt.scatter(ret[idx, 0], ret[idx, 1], c=colors[label], label=label, s=10,alpha = 0.7)

    plt.legend()
    # plt.ioff()
    # plt.show()

def latent(x,y,model_q,model_path,device,model_,plt_dir,plt_):
    datset = plt_custom_data(x,y)

    # model_q = model.Encoder_v2().to(device)
    path = os.path.join(model_path,model_) # path = 모델 상위 폴더 + 하위 폴더 + 모델
    model_q.load_state_dict(torch.load(path, map_location=torch.device('cpu')))  # gpu에서 저장한 모델을 cpu에서 불러오기

    # tr_model = model.Encoder().to(device)

    data = []     # data => x
    targets = []  # tatgets => y

    for m in tqdm.tqdm(datset):
        target = m[1]
        # target = target.int()
        targets.append(target)
        x = m[0]                                            # x_shape : (1,28,28)
        x = x.view(1, *x.shape)                             # enc의 input에 맞게 x reshape
        x = x.to(device)                                    # 저장된 모델에 올리기 위해서 tensor를 gpu에 올림
        latent = model_q(x)                                 # latent shape = (1,128)
        data.append(latent.detach().cpu().numpy()[0])       # latent.data -> latent.detach랑 같은 효과

    ret = TSNE(n_components=2, random_state=0).fit_transform(data)

    plt.ioff()

    show(testset, targets, ret)

    plt_path = os.path.join(plt_dir,plt_)

    plt.savefig(plt_path)
    plt.close()
