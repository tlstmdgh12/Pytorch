import model.structure.CNN as Cnn
import model.structure.DeepSMOTE as Deep
import action.Classification.signal.experiment_setting.DeepSMOTE_setting as exper
import load.Data_load as load
import pandas as pd
import collections
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset
import numpy as np
from sklearn.neighbors import NearestNeighbors
from torchsummary import summary
import time
import os
import warnings
import gc
gc.collect()
torch.cuda.empty_cache() #gpu 캐시 데이터 삭제 - gpu out-of-memory 해결
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
warnings.filterwarnings('always')

'========================================================================='
'============= DeepSMOTE 계열 1회 실험 소요 시간 약 30분 ====================='
'========================================================================='

if __name__=="__main__":

    ## 기존 shuffled recon loss =============================================================================================

    'S action ---------------------------------------------------------------------------------------------------------------'
    Major_x,Major_y=load.ONE_sample_Read('D:/Data/signal_data/array/normalization/10240')

    Major_x = Major_x[:4800]
    Major_y = Major_y[:4800]


    # minor 로드 / sample 갯수 10240 - (4850/3000), 5120 - (9700/6000), 2560 -(19400/12000)
    S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y=load.ONE_mi_sample_Read('D:/Data/signal_data/csv/normalization/10240',1,48,48*2,10240,42) #97,3

    Perform_Result_S,Confusion_Result_S = exper.DeepSMOTE_experiment_S(Major_x,Major_y,S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y,device,10,k=5)


    'M action --------------------------------------------------------------------------------------------------------------'

    Major_x,Major_y=load.ONE_sample_Read('D:/Data/signal_data/array/normalization/10240')

    Major_x = Major_x[:4800]
    Major_y = Major_y[:4800]

    # minor 로드 / sample 갯수 10240 - (4850/3000), 5120 - (9700/6000), 2560 -(19400/12000)
    S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y=load.ONE_mi_sample_Read('D:/Data/signal_data/csv/normalization/10240',1,64,64*2,10240,42) #97,3


    Perform_Result_M,Confusion_Result_M = exper.DeepSMOTE_experiment_M(Major_x,Major_y,S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y,device,10,k=5)


    'W action --------------------------------------------------------------------------------------------------------------'

    Major_x,Major_y=load.ONE_sample_Read('D:/Data/signal_data/array/normalization/10240')

    Major_x = Major_x[:4800]
    Major_y = Major_y[:4800]

    # minor 로드 / sample 갯수 10240 - (4850/3000), 5120 - (9700/6000), 2560 -(19400/12000)
    S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y=load.ONE_mi_sample_Read('D:/Data/signal_data/csv/normalization/10240',1,96,96*2,10240,42) #97,3

    Perform_Result_W,Confusion_Result_W = exper.DeepSMOTE_experiment_W(Major_x,Major_y,S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y,device,10,k=5)





    '===============Batchnorm 있는 버전 ====================================================================================='

    'S action -------------------------------------------------------------------------------------------------------------'
    Major_x,Major_y=load.ONE_sample_Read('D:/Data/signal_data/array/normalization/10240')

    Major_x = Major_x[:4800]
    Major_y = Major_y[:4800]

    # minor 로드 / sample 갯수 10240 - (4850/3000), 5120 - (9700/6000), 2560 -(19400/12000)
    S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y=load.ONE_mi_sample_Read('D:/Data/signal_data/csv/normalization/10240',1,48,48*2,10240,42) #97,3

    Perform_Result_S,Confusion_Result_S = exper.Batch_DeepSMOTE_experiment_S(Major_x,Major_y,S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y,device,10,k=5)


    'M action --------------------------------------------------------------------------------------------------------------'

    Major_x,Major_y=load.ONE_sample_Read('D:/Data/signal_data/array/normalization/10240')

    Major_x = Major_x[:4800]
    Major_y = Major_y[:4800]

    # minor 로드 / sample 갯수 10240 - (4850/3000), 5120 - (9700/6000), 2560 -(19400/12000)
    S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y=load.ONE_mi_sample_Read('D:/Data/signal_data/csv/normalization/10240',1,64,64*2,10240,42) #97,3


    Perform_Result_M,Confusion_Result_M = exper.Batch_DeepSMOTE_experiment_M(Major_x,Major_y,S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y,device,10,k=5)


    'W action --------------------------------------------------------------------------------------------------------------'

    Major_x,Major_y=load.ONE_sample_Read('D:/Data/signal_data/array/normalization/10240')

    Major_x = Major_x[:4800]
    Major_y = Major_y[:4800]

    # minor 로드 / sample 갯수 10240 - (4850/3000), 5120 - (9700/6000), 2560 -(19400/12000)
    S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y=load.ONE_mi_sample_Read('D:/Data/signal_data/csv/normalization/10240',1,96,96*2,10240,42) #97,3

    Perform_Result_W,Confusion_Result_W = exper.Batch_DeepSMOTE_experiment_W(Major_x,Major_y,S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y,device,10,k=5)








    '=================================================================================================================================='
    '============= shuffled recon loss -> latent에서 순서 섞는거 없애고, 같은 클래스 내에서만 계산하는 기능만 유지 ============================='
    '=================================================================================================================================='

    'S action -------------------------------------------------------------------------------------------------------------'
    # Major_x,Major_y=load.ONE_sample_Read('D:/Data/signal_data/array/normalization/10240')
    #
    # Major_x = Major_x[:4800]
    # Major_y = Major_y[:4800]
    #
    # # minor 로드 / sample 갯수 10240 - (4850/3000), 5120 - (9700/6000), 2560 -(19400/12000)
    # S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y=load.ONE_mi_sample_Read('D:/Data/signal_data/csv/normalization/10240',1,48,48*2,10240,42) #97,3
    #
    # Perform_Result_S,Confusion_Result_S = exper.DeepSMOTE_2_experiment_S(Major_x,Major_y,S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y,device,10,k=5)
    #
    #
    # 'M action --------------------------------------------------------------------------------------------------------------'
    # Major_x,Major_y=load.ONE_sample_Read('D:/Data/signal_data/array/normalization/10240')
    #
    # Major_x = Major_x[:4800]
    # Major_y = Major_y[:4800]
    #
    # # minor 로드 / sample 갯수 10240 - (4850/3000), 5120 - (9700/6000), 2560 -(19400/12000)
    # S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y=load.ONE_mi_sample_Read('D:/Data/signal_data/csv/normalization/10240',1,64,64*2,10240,42) #97,3
    #
    # Perform_Result_M,Confusion_Result_M = exper.DeepSMOTE_2_experiment_M(Major_x,Major_y,S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y,device,10,k=5)
    #
    # 'W action --------------------------------------------------------------------------------------------------------------'
    #
    # Major_x,Major_y=load.ONE_sample_Read('D:/Data/signal_data/array/normalization/10240')
    #
    # Major_x = Major_x[:4800]
    # Major_y = Major_y[:4800]
    #
    # # minor 로드 / sample 갯수 10240 - (4850/3000), 5120 - (9700/6000), 2560 -(19400/12000)
    # S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y=load.ONE_mi_sample_Read('D:/Data/signal_data/csv/normalization/10240',1,96,96*2,10240,42) #97,3
    #
    #
    # Perform_Result_W,Confusion_Result_W = exper.DeepSMOTE_2_experiment_W(Major_x,Major_y,S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y,device,10,k=5)
