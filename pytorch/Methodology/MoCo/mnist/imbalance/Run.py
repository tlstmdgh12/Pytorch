import torch
import warnings
import MoCo.MoCo_mnist.imbalance.Setting as set
import time

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
warnings.filterwarnings(action='ignore') #userwarning 감추기
torch.cuda.empty_cache() #gpu 캐시 데이터 삭제 - gpu out-of-memory 해결

'# train_mnist class별 데이터 개수 = 5923 6742 5958 6131 5842 5421 5941 6265 5851 5949'
'# test_mnist class별 데이터 개수 = 980 1135 1032 1010 982 892 958 1028 974 1009'
'# Min - W_imbal Tr 갯수 : 1061 / M_imbal Tr 갯수 : 706 / S_imbal Tr 갯수 : 529'
'# MJ+MI의 min - W_imbal Tr 갯수 : 6508 / M_imbal Tr 갯수 : 6144 / S_imbal Tr 갯수 : 5963'

class Args():
    name = ['W','M','S']
    ratio = [1/50, 1/75, 1/100]
    k_mi = [1150, 750, 500]
    k_all = []

# a = [5923, 6742, 5958, 6131, 5842, 5421, 5941, 6265, 5851, 5949]
# #
# for i in range(10):
#     print(int(a[i]/100))

total_start_time = time.time()

# k-> S = 6799
action1 = set.MoCo_mnist_2(exper_num_=10, mj_class=7, imbal_ratio=1/100, K=600,
                         moco_batch=32, moco_epochs=200,  moco_lr=0.0001,
                         lincls_epochs=30, csv_name=f'S_7_moco200.csv')
action1.Run(exper_name=f'S_7_moco200', fig_name=f'S_7_moco200.png')



'# Only mi ==========================================================================================='

action1 = set.MoCo_mnist(exper_num_=10, mj_class=7, imbal_ratio=1/100, K=800,
                         moco_batch=32, moco_epochs=100,  moco_lr=0.0001,
                         lincls_epochs=20, csv_name=f'S_7_moco200.csv')
action1.Run(exper_name=f'S_7_moco200', fig_name=f'S_7_moco200.png')


action1 = set.MoCo_mnist(exper_num_=10, mj_class=7, imbal_ratio=1/75, K=750,
                         moco_batch=16, moco_epochs=200,  moco_lr=0.0001,
                         lincls_epochs=20, csv_name='M_7_moco200.csv')
action1.Run(exper_name='M_7_moco200', fig_name='M_7_moco200.png')


action1 = set.MoCo_mnist(exper_num_=10, mj_class=5, imbal_ratio=1/50, K=1150,
                         moco_batch=16, moco_epochs=200,  moco_lr=0.0001,
                         lincls_epochs=20, csv_name='S_5_moco200.csv')
action1.Run(exper_name='S_5_moco200', fig_name='S_5_moco200.png')


for i in range(2):
    for j in range(10):
        action = set.MoCo_mnist(exper_num_=10, mj_class=j, imbal_ratio=Args.ratio[i], K=Args.k_mi[i],
                                moco_batch=32, moco_epochs=100, moco_lr=0.0001,
                                lincls_epochs=20, csv_name=f'{Args.name[i]}_{j}_moco100.csv')
        action.Run(exper_name=f'{Args.name[i]}_{j}_moco100', fig_name=f'{Args.name[i]}_{j}_moco100.png')




'#test set balance======================================================================================================'

'#moco_ep 100'
for i in range(10):
    action = set.MoCo_mnist_bal(exper_num_=10, mj_class=i, tr_mj_num=5000, imbal_ratio=1/50, K=1100,
                             moco_batch=32, moco_epochs=100, moco_lr=0.0001,
                             lincls_epochs=40, csv_name=f'W_{i}_moco100_bal.csv')
    action.Run(exper_name=f'W_{i}_bal', fig_name=f'W_{i}.png')

for i in range(10):
    action = set.MoCo_mnist_bal(exper_num_=10, mj_class=i, tr_mj_num=5000, imbal_ratio=1/75, K=700,
                             moco_batch=32, moco_epochs=100, moco_lr=0.0001,
                             lincls_epochs=40, csv_name=f'M_{i}_moco100_bal.csv')
    action.Run(exper_name=f'M_{i}_bal', fig_name=f'M_{i}.png')

for i in range(10):
    action = set.MoCo_mnist_bal(exper_num_=10, mj_class=i, tr_mj_num=5000, imbal_ratio=1/100, K=500,
                             moco_batch=32, moco_epochs=100, moco_lr=0.0001,
                             lincls_epochs=40, csv_name=f'S_{i}_moco100_bal.csv')
    action.Run(exper_name=f'S_{i}_bal', fig_name=f'S_{i}.png')


total_end_time = time.time()-total_start_time
print(f'{total_end_time/60:.2f}분')
































