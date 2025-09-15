import numpy as np
import matplotlib.pyplot as plt
import load.Data_load as load
from scipy.signal import savgol_filter

Major_x,Major_y=load.ONE_sample_Read('D:/Data/signal_data/array/normalization/10240')

Major_x = Major_x[:1]
Major_y = Major_y[:1]

S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y=load.ONE_mi_sample_Read('D:/Data/signal_data/csv/normalization/10240',1,1,1,10240,42) #97,3

sample_signal = S_Minor_x[2][2000:2200]
sample_signal = Major_x[0][:500]


'#1 원본 데이터 =========================================================================================================='


plt.plot(sample_signal)


'#2 가우시안 노이즈 추가한 데이터 ==========================================================================================='
plt.close()


std = 0.1
signal_len = sample_signal.shape[0]
signal_noise = np.zeros((signal_len),dtype=np.float)

for i in range(signal_len):
    make_noise = np.random.randn()
    set_noise = std*make_noise

    signal_noise[i] = sample_signal[i] + set_noise

plt.plot(signal_noise)



'#3 원본에서 스무딩한 데이터 ========================================================================================================'


#savgol_filter(data, window_size, polyorder = 다항식 차수)
smoothing_signal_1 =savgol_filter(sample_signal,5,2)
smoothing_signal_2 =savgol_filter(sample_signal,7,2)


plt.plot(smoothing_signal_1)
plt.plot(smoothing_signal_2)


def Augmentation_2(*raw_signals, std_ratio_1, std_ratio_2):

    '각 signal에서 2개씩 augmentation(query,key) '
    query = []
    key = []

    noise_signals_1 = []
    noise_signals_2 = []

    for idx, raw_signal in enumerate(raw_signals):

        for sig_idx in range(len(raw_signal)):

            # 원본 데이터
            raw_sig = raw_signal[sig_idx]

            # 가우시안 노이즈 추가한 데이터 1
            std_1 = std_ratio_1
            std_2 = std_ratio_2

            signal_len = len(raw_sig)

            signal_noise_1 = np.zeros(signal_len, dtype=np.float)
            signal_noise_2 = np.zeros(signal_len, dtype=np.float)

            for i in range(signal_len):
                make_noise_1 = np.random.randn()
                set_noise_1 = std_1 * make_noise_1

                signal_noise_1[i] = raw_sig[i] + set_noise_1


            for i in range(signal_len):
                make_noise_2 = np.random.randn()
                set_noise_2 = std_2 * make_noise_2

                signal_noise_2[i] = raw_sig[i] + set_noise_2

            noise_signals_1.append(signal_noise_1)
            noise_signals_2.append(signal_noise_2)

        query = np.array(noise_signals_1)
        key = np.array(noise_signals_2)

    return query, key




def latent_tr(tr_x,enc,enc_type,idx):

    tr_x = np.concatenate([tr_x[0],tr_x[1],tr_x[2]])
    tr_x = tr_x.reshape(tr_x.shape[0], 1, -1, 1)

    model_path = 'C:\\Users\\com\\Desktop\\pytorch\\model\\save\\moco'
    enc_path = os.path.join(model_path, enc_type)

    # 모델의 가중치만 가져오기
    enc.load_state_dict(torch.load(enc_path), strict=False)

    enc.eval()

    if idx == 4:
        x = tr_x[900*int(idx):]
    else :
        x = tr_x[900 * int(idx - 1) : 900 * int(idx)]


    with torch.no_grad():
        x = torch.Tensor(x)
        x = x.to(device)
        tr_z = enc(x)
        tr_z = tr_z.detach().cpu().numpy()

    return tr_z













