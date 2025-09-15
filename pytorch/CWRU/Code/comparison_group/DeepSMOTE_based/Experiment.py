import torch
import warnings
import time
import CWRU.Code.comparison_group.DeepSMOTE_based.Setting as set
warnings.filterwarnings(action='ignore') #userwarning 감추기
torch.cuda.empty_cache() #gpu 캐시 데이터 삭제 - gpu out-of-memory 해결
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

total_start_time = time.time()

act = set.DeepSMOTE_7(exper_num_=20, imbal_ratio=1/60,
                    deep_batch=64, deep_ep=20, deep_lr=0.0005,
                    lincls_ep=20, lincls_lr=0.0002, csv_name='7_S_normal.csv')
act.Run(exper_name='7_S_normal', fig_name='7_S_normal.png')


act = set.DeepSMOTE_7(exper_num_=20, imbal_ratio=1/40,
                    deep_batch=64, deep_ep=20, deep_lr=0.0005,
                    lincls_ep=40, lincls_lr=0.0002, csv_name='7_M_normal.csv')
act.Run(exper_name='7_M_normal', fig_name='7_M_normal.png')


act = set.DeepSMOTE_7(exper_num_=20, imbal_ratio=1/20,
                    deep_batch=64, deep_ep=20, deep_lr=0.0005,
                    lincls_ep=40, lincls_lr=0.0002, csv_name='7_W_normal.csv')
act.Run(exper_name='7_W_normal', fig_name='7_W_normal.png')































