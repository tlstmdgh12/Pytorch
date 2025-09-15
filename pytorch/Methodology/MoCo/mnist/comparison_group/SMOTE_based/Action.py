import torch
import warnings
import time
import MoCo.MoCo_mnist.comparison_group.SMOTE_based.Setting as set
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
warnings.filterwarnings(action='ignore') #userwarning 감추기
torch.cuda.empty_cache() #gpu 캐시 데이터 삭제 - gpu out-of-memory 해결


class Args():
    name = ['W','M','S']
    ratio = [1/50, 1/75, 1/100]

total_start_time = time.time()

for i in range(10):
    act_ex = set.Standard_SMOTE_mnist(exper_num_=10, mj_class=i, imbal_ratio=1/100,
                                    lincls_epochs=6, csv_name=f'S_{i}_SMOTE.csv')
    act_ex.Run(exper_name=f'S_{i}_SMOTE', fig_name=f'S_{i}_SMOTE.png')

for i in range(10):
    act_ex = set.Standard_SMOTE_mnist(exper_num_=10, mj_class=i, imbal_ratio=1/75,
                                    lincls_epochs=10, csv_name=f'M_{i}_SMOTE.csv')
    act_ex.Run(exper_name=f'M_{i}_SMOTE', fig_name=f'M_{i}_SMOTE.png')

for i in range(10):
    act_ex = set.Standard_SMOTE_mnist(exper_num_=10, mj_class=i, imbal_ratio=1/50,
                                    lincls_epochs=10, csv_name=f'W_{i}_SMOTE.csv')
    act_ex.Run(exper_name=f'W_{i}_SMOTE', fig_name=f'W_{i}_SMOTE.png')



for i in range(3):
    for j in range(10):
        act = set.Standard_SMOTE_mnist(exper_num_=1, mj_class=Args.name[i], imbal_ratio=Args.ratio[i],
                                          lincls_epochs=30, csv_name=f'{Args.name[i]}_{j}_SMOTE.csv')
        act.Run(exper_name=f'{Args.name[i]}_{j}_SMOTE', fig_name=f'{Args.name[i]}_{j}_SMOTE.png')

