import torch
import warnings
import time
import SimCLR.CWRU.main as main

warnings.filterwarnings(action='ignore') # userwarning 감추기
torch.cuda.empty_cache() # gpu 캐시 데이터 삭제 - gpu out-of-memory 해결

'# imbal_raito = 1/60, 1/40, 1/20'

simclr = main.SimCLR_Decision_tree(exper_num_=1, imbal_ratio=1/60,
                        simclr_batch_size=256, simclr_lr=0.0001, simclr_epochs=10, temperature=0.1,
                        csv_name='ex.csv')

simclr.Run(model_name='ex', fig_name='ex')

simclr = main.SimCLR_Random_forest(exper_num_=1, imbal_ratio=1/60,
                        simclr_batch_size=256, simclr_lr=0.0001, simclr_epochs=10, temperature=0.1,
                        csv_name='ex.csv')

simclr.Run(model_name='ex', fig_name='ex')



























