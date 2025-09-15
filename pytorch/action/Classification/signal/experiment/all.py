import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset,DataLoader,random_split
import model.structure.CNN as Cnn
import load as Data_load
import load.Data_load as load
import pandas as pd
import numpy as np
import csv
import math
import time
from sklearn.neighbors import NearestNeighbors
from matplotlib import pyplot as plt
from sklearn.metrics import accuracy_score, f1_score,precision_score, recall_score, confusion_matrix
import action.Imbalance_classification.signal.augmentation.CGAN_CNN as C
import action.Imbalance_classification.signal.augmentation.DeepSMOTE_CNN as Deep
import action.Imbalance_classification.signal.augmentation.DCGAN_CNN as DC
import action.Imbalance_classification.signal.augmentation.BAGAN_CNN as BA
import action.Imbalance_classification.signal.augmentation.Standard_SMOTE_CNN as Stand
import action.Imbalance_classification.signal.not_augmentation.Imbalance_CNN as Imbal

torch.cuda.empty_cache() #gpu 캐시 데이터 삭제 - gpu out-of-memory 해결
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

total_start_time = time.time()

'# Data load_S -------------------------------------------------------------------------------------------------------------'
Major_x,Major_y=load.ONE_sample_Read('D:/Data/signal_data/array/normalization/10240')

Major_x = Major_x[:4800]
Major_y = Major_y[:4800]

# minor 로드 / sample 갯수 10240 - (4850/3000), 5120 - (9700/6000), 2560 -(19400/12000)
S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y=load.ONE_mi_sample_Read('D:/Data/signal_data/csv/normalization/10240',1,48,48*2,10240,42) #97,3

'# Experiment_S ----------------------------------------------------------------------------------------------------------'

# Imbal_Perform_Result,Imbal_Confusion_Result = Imbal.Imbalance_experiment(Major_x,Major_y,S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y,device,20)

Stand_Perform_Result,Stand_Confusion_Result = Stand.Stand_SMOTE_experiment_S(Major_x,Major_y,S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y,device,10)

DC_Perform_Result,DC_Confusion_Result = DC.Dcgan_experiment_S(Major_x,Major_y,S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y,device,10)

C_Perform_Result,C_Confusion_Result = C.CGAN_experiment_S(Major_x,Major_y,S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y,device,10)

BA_Perform_Result,BA_Confusion_Result = BA.BAGAN_experiment_S(Major_x,Major_y,S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y,device,10)

Deep_Perform_Result,Deep_Confusion_Result = Deep.DeepSMOTE_experiment_S(Major_x,Major_y,S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y,device,10)


'# Data load_M -------------------------------------------------------------------------------------------------------------'
Major_x,Major_y=load.ONE_sample_Read('D:/Data/signal_data/array/normalization/10240')

Major_x = Major_x[:4800]
Major_y = Major_y[:4800]

# minor 로드 / sample 갯수 10240 - (4850/3000), 5120 - (9700/6000), 2560 -(19400/12000)
S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y=load.ONE_mi_sample_Read('D:/Data/signal_data/csv/normalization/10240',1,64,64*2,10240,42) #97,3

'# Experiment_M ----------------------------------------------------------------------------------------------------------'

# Imbal_Perform_Result,Imbal_Confusion_Result = Imbal.Imbalance_experiment(Major_x,Major_y,S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y,device,20)

Stand_Perform_Result,Stand_Confusion_Result = Stand.Stand_SMOTE_experiment_M(Major_x,Major_y,S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y,device,10)

DC_Perform_Result,DC_Confusion_Result = DC.Dcgan_experiment_M(Major_x,Major_y,S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y,device,10)


#여기부터 다시 진행#####
C_Perform_Result,C_Confusion_Result = C.CGAN_experiment_M(Major_x,Major_y,S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y,device,10)

BA_Perform_Result,BA_Confusion_Result = BA.BAGAN_experiment_M(Major_x,Major_y,S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y,device,10)

Deep_Perform_Result,Deep_Confusion_Result = Deep.DeepSMOTE_experiment_M(Major_x,Major_y,S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y,device,10)


'# Data load_W -------------------------------------------------------------------------------------------------------------'
Major_x,Major_y=load.ONE_sample_Read('D:/Data/signal_data/array/normalization/10240')

Major_x = Major_x[:4800]
Major_y = Major_y[:4800]

# minor 로드 / sample 갯수 10240 - (4850/3000), 5120 - (9700/6000), 2560 -(19400/12000)
S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y=load.ONE_mi_sample_Read('D:/Data/signal_data/csv/normalization/10240',1,96,96*2,10240,42) #97,3

'# Experiment_W ----------------------------------------------------------------------------------------------------------'

# Imbal_Perform_Result,Imbal_Confusion_Result = Imbal.Imbalance_experiment(Major_x,Major_y,S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y,device,20)

Stand_Perform_Result,Stand_Confusion_Result = Stand.Stand_SMOTE_experiment_W(Major_x,Major_y,S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y,device,10)

DC_Perform_Result,DC_Confusion_Result = DC.Dcgan_experiment_W(Major_x,Major_y,S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y,device,10)

C_Perform_Result,C_Confusion_Result = C.CGAN_experiment_W(Major_x,Major_y,S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y,device,10)

BA_Perform_Result,BA_Confusion_Result = BA.BAGAN_experiment_W(Major_x,Major_y,S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y,device,10)

Deep_Perform_Result,Deep_Confusion_Result = Deep.DeepSMOTE_experiment_W(Major_x,Major_y,S_Minor_x,S_Minor_y,W_Minor_x,W_Minor_y,device,20)



total_test_time = time.time() - total_start_time
print('총 실험 소요된 시간 ... : {:.2f}'.format(total_test_time))














