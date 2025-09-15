import model.structure.C_GAN as c
import torch
import load.Data_load as load
import numpy as np
torch.cuda.empty_cache() #gpu 캐시 데이터 삭제 - gpu out-of-memory 해결

#CGAN은 모든 signal class 전부 사용
'#1 Train CGAN ------------------------------------------------------------------------------------------------------------'
train_loader = c.data_loader('D:/Data/signal_data/csv/normalization/10240',96*2,96,96*2,64,10240,42)

#저장되는 모델 index 보기
Index = c.Train_and_save(10240,64,50,train_loader,0.5)

'#2 Save Generated data(by CGAN) -----------------------------------------------------------------------------------------'
## signal type label 순서= SB,SI,SOD,WB,WI,WOD
c.Save_csv(1200,1,'SB','cGAN_netG_10.pth')
c.Save_csv(1200,2,'SI','cGAN_netG_10.pth')
c.Save_csv(1200,3,'SOD','cGAN_netG_10.pth')
c.Save_csv(1200,4,'WB','cGAN_netG_10.pth')
c.Save_csv(1200,5,'WI','cGAN_netG_10.pth')
c.Save_csv(1200,6,'WOD','cGAN_netG_10.pth')

## G로 생성된 csv 파일 불러오기---------
G_SB_x,G_SB_y = load.G_Folder_data_Read('C:/Users/com/Desktop/pytorch/generated_csv/C_GAN/SB',4800,1)
G_SI_x,G_SI_y = load.G_Folder_data_Read('C:/Users/com/Desktop/pytorch/generated_csv/C_GAN/SI',4800,2)
G_SOD_x,G_SOD_y = load.G_Folder_data_Read('C:/Users/com/Desktop/pytorch/generated_csv/C_GAN/SOD',4800,3)
G_WB_x,G_WB_y = load.G_Folder_data_Read('C:/Users/com/Desktop/pytorch/generated_csv/C_GAN/WB',4800,4)
G_WI_x,G_WI_y = load.G_Folder_data_Read('C:/Users/com/Desktop/pytorch/generated_csv/C_GAN/WI',4800,5)
G_WOD_x,G_WOD_y = load.G_Folder_data_Read('C:/Users/com/Desktop/pytorch/generated_csv/C_GAN/WOD',4800,6)

##csv to numpy로 save
np.save('D:/Data/signal_data/array/generated/weak_imbalance/c_gan/SB/G_x.npy', G_SB_x)
np.save('D:/Data/signal_data/array/generated/weak_imbalance/c_gan/SB/G_y.npy', G_SB_y)

np.save('D:/Data/signal_data/array/generated/weak_imbalance/c_gan/SI/G_x.npy', G_SI_x)
np.save('D:/Data/signal_data/array/generated/weak_imbalance/c_gan/SI/G_y.npy', G_SI_y)

np.save('D:/Data/signal_data/array/generated/weak_imbalance/c_gan/SOD/G_x.npy', G_SOD_x)
np.save('D:/Data/signal_data/array/generated/weak_imbalance/c_gan/SOD/G_y.npy', G_SOD_y)

np.save('D:/Data/signal_data/array/generated/weak_imbalance/c_gan/WB/G_x.npy', G_WB_x)
np.save('D:/Data/signal_data/array/generated/weak_imbalance/c_gan/WB/G_y.npy', G_WB_y)

np.save('D:/Data/signal_data/array/generated/weak_imbalance/c_gan/WI/G_x.npy', G_WI_x)
np.save('D:/Data/signal_data/array/generated/weak_imbalance/c_gan/WI/G_y.npy', G_WI_y)

np.save('D:/Data/signal_data/array/generated/weak_imbalance/c_gan/WOD/G_x.npy', G_WOD_x)
np.save('D:/Data/signal_data/array/generated/weak_imbalance/c_gan/WOD/G_y.npy', G_WOD_y)

print('finish')



























