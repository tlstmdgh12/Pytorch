import torch
import warnings
import pytorch.Methodology.MoCo.CWRU.main as set

warnings.filterwarnings(action='ignore') #userwarning 감추기
torch.cuda.empty_cache() #gpu 캐시 데이터 삭제 - gpu out-of-memory 해결

Exper = set.MoCo_MLP(exper_num_=1, imbal_ratio=1/10, K=500,
                     moco_batch_size=64, moco_epochs=2, moco_lr=0.0005,
                     lincls_epochs=5, lincls_lr=0.001, csv_name='new_S.csv')

Exper.Run(model_name='ex', fig_name='ex')

Exper = set.MoCo_Random_forest(exper_num_=1, imbal_ratio=1/60, K=500,
                    moco_batch_size=64, moco_epochs=2, moco_lr=0.0001,
                    csv_name='ex.csv')

Exper.Run(model_name='ex', fig_name='ex')






