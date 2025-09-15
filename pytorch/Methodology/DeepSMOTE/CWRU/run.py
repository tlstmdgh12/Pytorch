import torch
import warnings
import time
import pytorch.Methodology.DeepSMOTE.CWRU.main as main

warnings.filterwarnings(action='ignore') # userwarning 감추기
torch.cuda.empty_cache() # gpu 캐시 데이터 삭제 - gpu out-of-memory 해결

deepsmote = main.DeepSMOTE_MLP(exper_num_=2,imbal_ratio= 1/60 ,
                                deep_batch=32,deep_ep=2, deep_lr=0.001,
                                cls_lr=0.001, cls_ep=5, csv_name='ex.csv')
deepsmote.Run(model_name='ex', fig_name='ex')


