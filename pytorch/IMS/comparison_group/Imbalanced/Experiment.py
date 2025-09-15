import torch
import warnings
import time
import IMS.comparison_group.Imbalanced.Setting as set
warnings.filterwarnings(action='ignore') #userwarning 감추기
torch.cuda.empty_cache() #gpu 캐시 데이터 삭제 - gpu out-of-memory 해결
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

total_start_time = time.time()

act = set.Long_Imbal(exper_num_=10, imbal_ratio=1/200,
                    lincls_ep=10, lincls_lr=0.0001, csv_name='Imbal_S_not_normal.csv')
act.Run(exper_name='Imbal_S_not_normal', fig_name='Imbal_S_not_normal.png')


act = set.Long_Imbal(exper_num_=10, imbal_ratio=1/150,
                    lincls_ep=10, lincls_lr=0.0001, csv_name='Imbal_M_not_normal_2.csv')
act.Run(exper_name='Imbal_M_not_normal_2', fig_name='Imbal_M_not_normal_2.png')


act = set.Long_Imbal(exper_num_=10, imbal_ratio=1/100,
                    lincls_ep=10, lincls_lr=0.0005, csv_name='Imbal_W_normal_2.csv')
act.Run(exper_name='Imbal_W_normal_2', fig_name='Imbal_W_normal_2.png')



