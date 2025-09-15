import torch
import warnings
import MoCo.models as model
import CWRU.Code.Moco.Setting as set
import time
warnings.filterwarnings(action='ignore') #userwarning 감추기
torch.cuda.empty_cache() #gpu 캐시 데이터 삭제 - gpu out-of-memory 해결

'Train 개수 : S - 102 / M - 396 / W - 792'


'#signal len 1024'
act = set.MoCo_CWRU_mi_7(exper_num_=20, imbal_ratio=1/60, K=5000,
                    moco_batch_size=64, moco_epochs=50, moco_lr=0.0001,moco_save_loss=0.0001,
                    lincls_ep=50, lincls_lr=0.001, csv_name='1024_mi_14_s_notnormal_2.csv')
act.Run(model_name='1024_mi_14_s_notnormal_2', fig_name='1024_mi_14_s_notnormal_2.png')



act = set.MoCo_CWRU_mi_7(exper_num_=20, imbal_ratio=1/40, K=5000,
                    moco_batch_size=64, moco_epochs=50, moco_lr=0.0001,moco_save_loss=0.0001,
                    lincls_ep=50, lincls_lr=0.0005, csv_name='M_notnormal.csv')
act.Run(model_name='M_notnormal', fig_name='M_notnormal.png')



act = set.MoCo_CWRU_mi_7(exper_num_=20, imbal_ratio=1/20, K=5000,
                    moco_batch_size=64, moco_epochs=50, moco_lr=0.0001,moco_save_loss=0.0001,
                    lincls_ep=50, lincls_lr=0.0005, csv_name='W_notnormal.csv')
act.Run(model_name='W_notnormal', fig_name='W_notnormal.png')







total_start_time = time.time()


act = set.Medium_MoCo_CWRU_mi_7(exper_num_=10, imbal_ratio=1/60, K=1300,
                    moco_batch_size=32, moco_epochs=50, moco_lr=0.0001,moco_save_loss=0.0001,
                    lincls_ep=200, lincls_lr=0.001, csv_name='class_mi_7_s.csv')
act.Run(model_name='class_mi_7_s', fig_name='class_mi_7_s.png')


act = set.Medium_MoCo_CWRU_mi_7(exper_num_=5, imbal_ratio=1/40, K=28,
                    moco_batch_size=8, moco_epochs=20, moco_lr=0.0001,moco_save_loss=0.0001,
                    lincls_ep=200, lincls_lr=0.001, csv_name='class_mi_16_s.csv')
act.Run(model_name='class_mi_16_s', fig_name='class_mi_16_s.png')


act = set.Medium_MoCo_CWRU_mi_7(exper_num_=5, imbal_ratio=1/20, K=500,
                    moco_batch_size=64, moco_epochs=200, moco_lr=0.0001,moco_save_loss=0.0001,
                    lincls_ep=30, lincls_lr=0.0005, csv_name='class_16_S.csv')
act.Run(model_name='class_16_S', fig_name='class_16_S.png')









