import torch
import warnings
import time
import CWRU.Code.comparison_group.SMOTE_based.Setting as set
warnings.filterwarnings(action='ignore') #userwarning 감추기
torch.cuda.empty_cache() #gpu 캐시 데이터 삭제 - gpu out-of-memory 해결
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

total_start_time = time.time()


act = set.Medium_Standard_SMOTE_7(exper_num_=10, imbal_ratio=1/60,
                            lincls_ep=15, lincls_lr=0.0001,  csv_name='S_normal.csv')
act.Run(exper_name='S_normal', fig_name='S_normal.png')


act = set.Standard_SMOTE_7(exper_num_=10, imbal_ratio=1/40,
                            lincls_ep=10, lincls_lr=0.0001,  csv_name='M_normal.csv')
act.Run(exper_name='M_normal', fig_name='M_normal.png')


act = set.Standard_SMOTE_7(exper_num_=10, imbal_ratio=1/20,
                            lincls_ep=20, lincls_lr=0.0001,  csv_name='W_normal.csv')
act.Run(exper_name='W_normal', fig_name='W_normal.png')




