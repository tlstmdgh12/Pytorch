import torch
import os
import tqdm
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from scipy.signal import savgol_filter
from torch.utils.data import Dataset,DataLoader


"""
Dataset 전처리 및 plot 관련
"""

class Test_custom_data(Dataset):
    def __init__(self,x,y):
        self.x = torch.FloatTensor(x)         # FloatTensor = 32비트의 부동 소수점 꼴의 텐서 자료형
        self.x = self.x.reshape(-1,1,1024,1)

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
def Data_sampling(normal_path,faults_path,x,y, imbal_ratio,split_ratio):

    N_x, N_y = Data_load(normal_path, 'N_x', 'N_y')

    for i in range(len(x)):
        locals()[f'{x[i]}'], locals()[f'{y[i]}'] = Data_load(faults_path, f'{x[i]}', f'{y[i]}')

    # Tr, Te, imbal ratio 설정 =========================
    mj_tr_size = int((len(N_x) / 10) * split_ratio)

    mi_sample_size = int(len(N_x) * imbal_ratio)
    mi_tr_size = int((mi_sample_size / 10) * split_ratio)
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
        # signal_noise = np.zeros(signal_len, dtype=np.float)
        signal_noise = np.zeros(signal_len, dtype=np.float64)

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

def show(test_set, targets, ret):
    target_ids = range(len(set(targets)))

    colors = ['r', 'g', 'b', 'c', 'm', 'y', 'k']

    plt.figure(figsize=(12, 10),dpi=200)

    ax = plt.subplot(aspect='equal')
    for label in set(targets):
        idx = np.where(np.array(targets) == label)[0]
        plt.scatter(ret[idx, 0], ret[idx, 1], c=colors[label], label=label, s=10,alpha = 0.7)
def latent_(te_x,te_y,model_q,model_path,model_,plt_dir,plt_):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    testset = Test_custom_data(te_x,te_y)

    # model_q = model.Encoder_v2().to(device)
    path = os.path.join(model_path,model_) # path = 모델 상위 폴더 + 하위 폴더 + 모델
    model_q.load_state_dict(torch.load(path, map_location=torch.device('cpu')))  # gpu에서 저장한 모델을 cpu에서 불러오기

    # tr_model = model.Encoder().to(device)

    data = []
    targets = []

    for m in tqdm.tqdm(testset):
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

