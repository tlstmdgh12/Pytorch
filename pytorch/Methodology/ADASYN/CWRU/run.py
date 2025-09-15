import torch
import warnings
import time
import Methodology.ADASYN.CWRU.main as main

warnings.filterwarnings(action='ignore') # userwarning 감추기
torch.cuda.empty_cache() # gpu 캐시 데이터 삭제 - gpu out-of-memory 해결


smote = main.SMOTE_MLP(exper_num_=2, imbal_ratio=1/100, k=5, generated_num=2000,
                    cls_lr=0.0001, cls_ep=10, csv_name='ex.csv')
smote.Run()








