import torch
import warnings
import time
import pytorch.Methodology.DCGAN.Simulator.main as main

warnings.filterwarnings(action='ignore') # userwarning 감추기
torch.cuda.empty_cache() # gpu 캐시 데이터 삭제 - gpu out-of-memory 해결

dcgan = main.DCGAN_MLP(exper_num_=2, mj_num=480, s_mi_num=48, w_mi_num=96,
                       gan_batch=16, gan_lr=0.0005, gan_epochs=10, generated_num = 25,
                        cls_lr=0.0005, cls_epochs=10, csv_name='ex.csv')
dcgan.Run(model_name='ex', fig_name='ex')


