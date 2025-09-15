import torch
import warnings
import time
import pytorch.Methodology.BAGAN.Simulator.main as main

warnings.filterwarnings(action='ignore') # userwarning 감추기
torch.cuda.empty_cache() # gpu 캐시 데이터 삭제 - gpu out-of-memory 해결



bagan = main.BAGAN_MLP(exper_num_=2, mj_num=500, s_mi_num=50, w_mi_num=50,
                        vae_batch=32, vae_lr=0.001, vae_ep=2,
                        gan_batch=32, gan_lr=0.001, gan_ep=2,
                        cls_lr=0.001, cls_ep=5, csv_name='ex.csv')

bagan.Run(model_name='ex')