import torch
import warnings
import time
import IMS.comparison_group.DeepSMOTE.Setting as set
warnings.filterwarnings(action='ignore') #userwarning 감추기
torch.cuda.empty_cache() #gpu 캐시 데이터 삭제 - gpu out-of-memory 해결
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

total_start_time = time.time()

act = set.DeepSMOTE_(exper_num_=20, imbal_ratio=1/200,
                    deep_batch=64, deep_ep=20, deep_lr=0.0001,
                    lincls_ep=10, lincls_lr=0.001, csv_name='S_normal.csv')
act.Run(exper_name='S_normal', fig_name='S_normal.png')



