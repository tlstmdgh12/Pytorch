import torch
import warnings
import time
import pytorch.Methodology.CGAN.Simulator.main as main

warnings.filterwarnings(action='ignore') # userwarning 감추기
torch.cuda.empty_cache() # gpu 캐시 데이터 삭제 - gpu out-of-memory 해결

ex_1 = main.CGAN_MLP(exper_num_=2, mj_num=480, s_mi_num=64, w_mi_num=64*2,
                    cgan_batch=64, cgan_lr=0.0001, cgan_epochs=3, generated_num=10,
                     cls_lr=0.001,cls_epochs=3, csv_name='ex.csv' )

ex_1.Run(model_name='ex_1', fig_name='ex_1')




