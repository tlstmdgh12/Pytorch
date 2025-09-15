import torch
import warnings
# import MoCo.Simulator.models as model
import Methodology.MoCo.Simulator.main as set
import time

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
warnings.filterwarnings(action='ignore') # userwarning 감추기
torch.cuda.empty_cache() # gpu 캐시 데이터 삭제 - gpu out-of-memory 해결
#deepsmote의 조건과 동일하게 실험 후 비교

# exper_1 = set.AE_MoCo_exper_setting_1(exper_num_=10,mj_num=3000,s_mi_num=50,w_mi_num=60,K=2100,
#                                     ae_batch_size=48,ae_epochs=50, ae_lr=0.0005,
#                                     moco_batch_size=48,moco_epochs=100,moco_lr=0.0001)
#
# exper_1.Run(model_name='exper1',fig_name='exper1')
#
#
#
# exper_2 = set.AE_MoCo_exper_setting_2(exper_num_=10,mj_num=3000,s_mi_num=50,w_mi_num=60,K=2100,
#                                     ae_batch_size=48,ae_epochs=50, ae_lr=0.0005,
#                                     moco_batch_size=48,moco_epochs=100,moco_lr=0.0001)
#
#
# exper_2.Run(model_name='exper_2',fig_name='exper_2')
#
#
#
# exper_3 = set.AE_MoCo_exper_setting_3(exper_num_=10,mj_num=3000,s_mi_num=50,w_mi_num=60,K=2100,
#                                     ae_batch_size=48,ae_epochs=50, ae_lr=0.0005,
#                                     moco_batch_size=48,moco_epochs=100,moco_lr=0.0001)
#
#
# exper_3.Run(model_name='exper_3',fig_name='exper_3')
total_start_time = time.time()
'# only mi 일때 train 개수 = S(301), M(400), W(603) -> train 개수 - (batch size*2) = K 사이즈'
'# mj를 s_mi 만큼 샘플링 = moco_z / k크기 = S(333), M(443), W(670)'
'# mj를 전체 mi 만큼 샘플링 = moco_z / k크기 = S(602), M(800), W(120 6)'
'# 전체 데이터 전부 = moco_z / k크기 = S(3360), M(3400), W(3450)'

'# M값 비교 ============================================================================================================='



moco_M = set.MoCo_MLP(exper_num_=5, mj_num=480, s_mi_num=48, w_mi_num=48 * 2, K=300,
                        moco_batch_size=64, moco_epochs=20, moco_lr=0.0001,M=0.999,
                        lincls_epochs=50, lincls_lr=0.001, csv_name=f'new_S.csv')

moco_M.Run(model_name=f'new_S',fig_name=f'new_S')


moco_M = set.MoCo_MLP(exper_num_=5, mj_num=4800, s_mi_num=64, w_mi_num=64 * 2, K=3000,
                        moco_batch_size=64, moco_epochs=20, moco_lr=0.0001,M=0.999,
                        lincls_epochs=50, lincls_lr=0.001, csv_name=f'new_M.csv')

moco_M.Run(model_name=f'new_M',fig_name=f'new_M')


moco_W = set.MoCo_MLP(exper_num_=5, mj_num=4800, s_mi_num=96, w_mi_num=96 * 2, K=3000,
                        moco_batch_size=64, moco_epochs=20, moco_lr=0.0001,M=0.999,
                        lincls_epochs=50, lincls_lr=0.001, csv_name=f'new_W.csv')

moco_M.Run(model_name=f'new_W',fig_name=f'new_W')


'# plot 비교'

ex = set.MoCo_MLP_plt(exper_num_=10, mj_num=4800, s_mi_num=64, w_mi_num=64 * 2, K=100,
                    moco_batch_size=64, moco_epochs=2, moco_lr=0.0001,M=0.999,
                      plt_sub_dir = 'latent_space\\augmentation\\파라미터설정_4')

ex.Run(model_name=f'new_W',fig_name=f'ex_3')
`+








ex_2 = set.MoCo_MLP_plt(exper_num_=10, mj_num=4800, s_mi_num=64, w_mi_num=64 * 2, K=3300,
                    moco_batch_size=128, moco_epochs=20, moco_lr=0.0001,M=0.999,
                      plt_sub_dir = 'latent_space\\augmentation\\파라미터설정_3')

ex_2.Run(model_name=f'new_W',fig_name=f'ex')

