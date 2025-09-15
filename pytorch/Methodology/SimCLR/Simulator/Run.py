import torch
import warnings
import time
import SimCLR.Simulator.main as main

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
warnings.filterwarnings(action='ignore') # userwarning 감추기
torch.cuda.empty_cache() # gpu 캐시 데이터 삭제 - gpu out-of-memory 해결

simclr = main.SimCLR_SVM(exper_num_=2, mj_num=480, s_mi_num=96, w_mi_num=96*2,
                      simclr_batch_size=256, simclr_lr=0.0001, simclr_epochs=10,temperature=0.05, csv_name='ex_SVM.csv')
simclr.Run(model_name='ex', fig_name='ex')


simclr = main.SimCLR_MLP(exper_num_=2, mj_num=480, s_mi_num=96, w_mi_num=96*2,
                      simclr_batch_size=256, simclr_lr=0.0001, simclr_epochs=10,temperature=0.05,
                         lincls_lr=0.0001, lincls_epochs=10, csv_name='ex_MLP.csv')
simclr.Run(model_name='ex', fig_name='ex')




simclr = main.SimCLR_KNN(exper_num_=2, mj_num=480, s_mi_num=96, w_mi_num=96 * 2,
                         simclr_batch_size=256, simclr_lr=0.0001, simclr_epochs=10, temperature=0.05,
                         csv_name='ex_KNN.csv')
simclr.Run(model_name='ex', fig_name='ex')


simclr = main.SimCLR_Decision_tree(exper_num_=2, mj_num=480, s_mi_num=96, w_mi_num=96 * 2,
                         simclr_batch_size=256, simclr_lr=0.0001, simclr_epochs=10, temperature=0.05,
                         csv_name='ex_Tree.csv')
simclr.Run(model_name='ex', fig_name='ex')


simclr = main.SimCLR_Random_forest(exper_num_=1, mj_num=480, s_mi_num=96, w_mi_num=96*2,
                      simclr_batch_size=256, simclr_lr=0.0001, simclr_epochs=20,temperature=0.05, csv_name='ex_forest.csv')
simclr.Run(model_name='ex', fig_name='ex')


print('끝')


































