import model.structure.BAGAN as BA
import load.Data_load as load
import torch
import random
import numpy as np
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
torch.cuda.empty_cache() #gpu 캐시 데이터 삭제 - gpu out-of-memory 해결

'Train ----------------------------------------------------------------------------------------------------------------'

#1 data loader
train_loader = BA.data_loader(4800,96,96*2,128,42)

# #2-1 Vae train
BA.Vae(0.0001,30,train_loader,0.5,30)

# #2-2 multivariate normal distribution(다변량 정규 분포)를 통해 각 class 별로 latent vector 생성
BA.latent_space('enc_20.pth',train_loader,30)

# #3 GAN train
BA.Gan_train(30,'enc_20.pth','dec_20.pth',train_loader,0.0001,30,3.0)

'#Generate--------------------------------------------------------------------------------------------------------------'

# Generate 후 csv파일로 저장 , (signal type label 순서= SB,SI,SOD,WB,WI,WOD)
BA.Save_csv(4800,1,'SB','BAGAN_G_4.pth',30)
BA.Save_csv(4800,2,'SI','BAGAN_G_4.pth',30)
BA.Save_csv(4800,3,'SOD','BAGAN_G_4.pth',30)
BA.Save_csv(4800,4,'WB','BAGAN_G_4.pth',30)
BA.Save_csv(4800,5,'WI','BAGAN_G_4.pth',30)
BA.Save_csv(4800,6,'WOD','BAGAN_G_4.pth',30)

#G로 생성된 csv파일 불러오기
G_SB_x,G_SB_y = load.G_Folder_data_Read('C:/Users/com/Desktop/pytorch/generated_csv/BAGAN/SB',4800,1)
G_SI_x,G_SI_y = load.G_Folder_data_Read('C:/Users/com/Desktop/pytorch/generated_csv/BAGAN/SI',4800,2)
G_SOD_x,G_SOD_y = load.G_Folder_data_Read('C:/Users/com/Desktop/pytorch/generated_csv/BAGAN/SOD',4800,3)
G_WB_x,G_WB_y = load.G_Folder_data_Read('C:/Users/com/Desktop/pytorch/generated_csv/BAGAN/WB',4800,4)
G_WI_x,G_WI_y = load.G_Folder_data_Read('C:/Users/com/Desktop/pytorch/generated_csv/BAGAN/WI',4800,5)
G_WOD_x,G_WOD_y = load.G_Folder_data_Read('C:/Users/com/Desktop/pytorch/generated_csv/BAGAN/WOD',4800,6)

#csv to numpy로 save
np.save('D:/Data/signal_data/array/generated/week_imbalance/bagan/SB/G_x.npy', G_SB_x)
np.save('D:/Data/signal_data/array/generated/week_imbalance/bagan/SB/G_y.npy', G_SB_y)

np.save('D:/Data/signal_data/array/generated/week_imbalance/bagan/SI/G_x.npy', G_SI_x)
np.save('D:/Data/signal_data/array/generated/week_imbalance/bagan/SI/G_y.npy', G_SI_y)

np.save('D:/Data/signal_data/array/generated/week_imbalance/bagan/SOD/G_x.npy', G_SOD_x)
np.save('D:/Data/signal_data/array/generated/week_imbalance/bagan/SOD/G_y.npy', G_SOD_y)

np.save('D:/Data/signal_data/array/generated/week_imbalance/bagan/WB/G_x.npy', G_WB_x)
np.save('D:/Data/signal_data/array/generated/week_imbalance/bagan/WB/G_y.npy', G_WB_y)

np.save('D:/Data/signal_data/array/generated/week_imbalance/bagan/WI/G_x.npy', G_WI_x)
np.save('D:/Data/signal_data/array/generated/week_imbalance/bagan/WI/G_y.npy', G_WI_y)

np.save('D:/Data/signal_data/array/generated/week_imbalance/bagan/WOD/G_x.npy', G_WOD_x)
np.save('D:/Data/signal_data/array/generated/week_imbalance/bagan/WOD/G_y.npy', G_WOD_y)

print('save array finish')

















