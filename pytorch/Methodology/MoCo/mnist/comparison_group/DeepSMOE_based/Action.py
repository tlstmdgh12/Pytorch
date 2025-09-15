import torch
import warnings
import time
import MoCo.MoCo_mnist.comparison_group.DeepSMOE_based.Setting as set
warnings.filterwarnings(action='ignore') #userwarning 감추기
torch.cuda.empty_cache() #gpu 캐시 데이터 삭제 - gpu out-of-memory 해결

'# train_mnist class별 데이터 개수 = 5923 6742 5958 6131 5842 5421 5941 6265 5851 5949'
'# test_mnist class별 데이터 개수 = 980 1135 1032 1010 982 892 958 1028 974 1009'

class Args():
    name = ['W','M','S']
    ratio = [1/50, 1/75, 1/100]

total_start_time = time.time()


act = set.DeepSMOTE_mnist(exper_num_=10, mj_class=7, imbal_ratio=1/100,
                          deep_batch=64, deep_ep=100, deep_lr=0.001,
                          lincls_ep=10, csv_name='S_7_Deep100.csv')
act.Run(exper_name='S_7_Deep100', fig_name='S_7_Deep100.png')



for i in range(3):
    for j in range(10):
        act = set.DeepSMOTE_mnist(exper_num_=10, mj_class=j, imbal_ratio=Args.ratio[i],
                                  deep_batch=64, deep_ep=100, deep_lr=0.001,
                                  lincls_ep=10, csv_name=f'{Args.name[i]}_{j}_Deep100.csv')
        act.Run(exper_name=f'{Args.name[i]}_{j}_Deep100', fig_name=f'{Args.name[i]}_{j}_Deep100.png')


total_end_time = time.time()-total_start_time
print(f'{total_end_time/60:.2f}분')




