import torch
import os
import numpy as np
import pandas as pd
import SKADA.deepsmote_64.preprocessing as pre
import SKADA.deepsmote_64.train as tr
import SKADA.deepsmote_64.model as model
import SKADA.deepsmote_64.oversampling as over
from torch.utils.data import Dataset,DataLoader
from sklearn.model_selection import StratifiedShuffleSplit
from collections import Counter

df_len = 64
data_dir = 'C:\\Users\\com\\Desktop\\SKADA_hack'
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
model_name = 'deepsmote.pth'
pre_recall_f1_path = 'C:\\Users\\com\\Desktop\\SKADA_hack\\deepsmote\\\pre_recall_f1'
confusion_path = 'C:\\Users\\com\\Desktop\\SKADA_hack\\deepsmote\\confusion'
perform_csv_name = 'deepsmote.csv'

for i in range(2):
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


    Enc = model.Encoder_2().to(device)
    Dec = model.Decoder_2().to(device)

    # for param in Enc.parameters():
    #     print(param)

    trained_enc, trained_dec = tr.DeepSMOTE_train(tr_x,tr_y,128,device,0.0005,Enc,Dec,50)


    # oversampling
    sum_x, sum_y = over.Oversamp_z(Enc,Dec,trained_enc,trained_dec,tr_x,tr_y,device)

    len((sum_y[sum_y==0]))
    len((sum_y[sum_y==1]))


    cls_trainset = tr.Custom_data(sum_x, sum_y)
    cls_trainloader = DataLoader(cls_trainset, batch_size=128, shuffle=True)

    cls_valset = tr.Custom_data(val_x, val_y)
    cls_valloader = DataLoader(cls_valset, batch_size=64, shuffle=True)


    # for param in Classifier_.parameters():
    #     print(param)
    Classifier_ = model.Classifier().to(device)

    trained_cls, confusion, precision, recall, f1 = tr.Pre_recall_f1(cls_trainloader, cls_valloader,
                                            Classifier_, device, 0.0005, 50)
#
#     for param in Classifier_.parameters():
#         print(param)
# # pre_recall_f1_path = os.path.join(pre_recall_f1_path)
# # confusion_path = os.path.join(confusion_path)
# #
# # if not os.path.exists(pre_recall_f1_path):
# #     os.makedirs(pre_recall_f1_path)
# #
# # if not os.path.exists(confusion_path):
# #     os.makedirs(confusion_path)
# #
# # # precision, recall, f1-score 저장 / to_csv(경로+csv파일명)
# # Perform_Result = np.array(Perform_Result)
# # df_1 = pd.DataFrame(Perform_Result)
# # df_1.to_csv(os.path.join(pre_recall_f1_path, perform_csv_name), index=False, header=False)
# #
# # # confusion matrix 저장
# # Confusion_Result = np.array(Confusion_Result)
# # Confusion_Result = Confusion_Result.reshape((-1, 2))
# # df_2 = pd.DataFrame(Confusion_Result)
# # df_2.to_csv(os.path.join(confusion_path, perform_csv_name), index=False, header=False)

# Classifier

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