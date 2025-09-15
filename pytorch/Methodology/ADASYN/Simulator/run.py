import torch
import warnings
import time
import Methodology.ADASYN.Simulator.main as main

warnings.filterwarnings(action='ignore') # userwarning 감추기
torch.cuda.empty_cache() # gpu 캐시 데이터 삭제 - gpu out-of-memory 해결


adasyn = main.ADASYN_MLP(exper_num_=2, mj_num=500, s_mi_num=50, w_mi_num=50,k=5,
                    cls_lr=0.001, cls_ep=5, csv_name='ex.csv')

adasyn.Run()


















