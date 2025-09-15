import torch
import os
import copy
import numpy as np
import pandas as pd
import SKADA.moco_64.preprocessing as pre
import SKADA.moco_64.train as tr
import SKADA.moco_64.model as model
import SKADA.moco_64.oversampling as over
from torch.utils.data import Dataset,DataLoader
from sklearn.model_selection import StratifiedShuffleSplit
from collections import Counter
from sklearn.preprocessing import (StandardScaler, Normalizer, MinMaxScaler, MaxAbsScaler)

df_len = 64
K=1500 #dicitionay 크기
generated_num=2500
data_dir = 'C:\\Users\\com\\Desktop\\SKADA_hack'
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
scaler_ = MinMaxScaler()


x, serial_key, feature_keys = pre.read_csv(data_dir,'train.csv')
x = x.drop(columns='Y')
x = pre.scaling(x,feature_keys,df_len)
x = np.array(x, dtype=np.float32).reshape(-1, df_len, 17) # (샘플 개수, signal_len, channel)

y = pd.read_csv(os.path.join(data_dir, "train_y.csv"), index_col='Serial Number')
y = np.array(y, dtype=np.int64).reshape(-1,)

splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)

for train_idx, val_idx in splitter.split(x, y):
    tr_x, val_x = x[train_idx], x[val_idx]
    tr_y, val_y = y[train_idx], y[val_idx]

query, key = tr.Augmentation(tr_x,std_ratio=0.3)

model_q = model.Encoder_2().to(device)
model_k = copy.deepcopy(model_q)


# oversampling
trained_q = tr.MoCo_train(query, key, model_q, model_k, device, K, moco_batchsize=128,
              moco_lr=0.001, moco_epoch=100, temp=0.07)  # self.model = model_name


# oversampling
G_z, G_y = over.Oversamp_z(model_q,trained_q,tr_x,tr_y,device, generated_num, 5)

tr_z = over.latent_z(tr_x,model_q,trained_q,device)
val_z = over.latent_z(val_x,model_q,trained_q,device)

Sum_Train_z = np.concatenate((tr_z, G_z))
Sum_Train_y = np.concatenate((tr_y, G_y))


cls_trainset = tr.Cls_custom_data(Sum_Train_z, Sum_Train_y)
cls_trainloader = DataLoader(cls_trainset, batch_size=128, shuffle=True)

cls_valset = tr.Cls_custom_data(val_z, val_y)
cls_valloader = DataLoader(cls_valset, batch_size=64, shuffle=True)



# for param in Classifier_.parameters():
#     print(param)
Classifier_ = model.Latent_lincls().to(device)

rained_cls, confusion, precision, recall, f1 = tr.Pre_recall_f1(cls_trainloader, cls_valloader,
                                        Classifier_, device, 0.001, 40)

'#Test'
submission = pd.read_csv(os.path.join(data_dir, 'test_y.csv'), index_col='Serial Number')

test_x, serial_key, feature_keys = pre.read_csv(data_dir,'test_x.csv')
test_x = pre.scaling(test_x, feature_keys, df_len)
test_x = np.array(test_x, dtype=np.float32).reshape(-1, df_len, 17)  # (샘플 개수, signal_len, channel)

class Test_Custom_data(Dataset):
    def __init__(self,x_data):
        self.x_data = x_data.reshape(-1,17,64,1)
        self.len = self.x_data.shape[0]
        self.x_data = torch.FloatTensor(self.x_data)    # FloatTensor = 32비트의 부동 소수점 꼴의 텐서 자료형

    def __getitem__(self, index):                       # __getitem__ : 인스턴스 인덱스 접근 method
        return self.x_data[index]

    def __len__(self):                                  # __len__(self) : 인스턴스의 리스트 길이를 반환하는 함수
        return self.len

cls_testset = Test_Custom_data(test_x)
cls_testloader = DataLoader(cls_testset, batch_size=128, shuffle=True)

Pred_Y = []

Classifier_.load_state_dict(trained_cls)

with torch.no_grad():
    Classifier_.eval()
    for data in cls_testloader:
        x = data.to(device)
        outputs = Classifier_(x)
        pred_y = outputs.max(1, keepdim=True)[1]  # torch.max() -> 최대값과 최대값의 위치반환
        Pred_Y.append(pred_y)


pred_y_list = [tensor.detach().cpu().numpy().flatten().tolist() for tensor in Pred_Y]
flat_pred_y = [item for sublist in pred_y_list for item in sublist]
Counter(flat_pred_y)

submission['Y'] = flat_pred_y

len(tr_y[tr_y==0])
len(tr_y[tr_y==1])