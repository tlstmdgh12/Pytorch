import torch
import warnings
import MoCo.models as model
import IMS.MoCo.Setting as set
import time
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
warnings.filterwarnings(action='ignore') #userwarning 감추기
torch.cuda.empty_cache() #gpu 캐시 데이터 삭제 - gpu out-of-memory 해결

total_start_time = time.time()


act = set.MoCo_IMS_mi_3_1024(exper_num_=10, imbal_ratio=1/150, K=2500,
                    moco_batch_size=16, moco_epochs=20, moco_lr=0.0001,moco_save_loss=0.0001,
                    lincls_ep=5, lincls_lr=0.0001, csv_name='class_mi_3_s.csv')
act.Run(model_name='class_mi_3_s', fig_name='class_mi_3_s.png')




act = set.MoCo_IMS_mi_3(exper_num_=3, imbal_ratio=1/200, K=2500,
                    moco_batch_size=64, moco_epochs=20, moco_lr=0.0001,moco_save_loss=0.0001,
                    lincls_ep=30, lincls_lr=0.0005, csv_name='class_mi_3_s.csv')
act.Run(model_name='class_mi_3_s', fig_name='class_mi_3_s.png')











