import torch
import os
import random
import numpy as np
import pandas as pd
import SKADA.deepsmote.preprocessing as pre
import SKADA.deepsmote.train as tr
import SKADA.deepsmote.model as model
import SKADA.deepsmote.oversampling as over
from torch.utils.data import Dataset,DataLoader
from sklearn.model_selection import StratifiedShuffleSplit
from collections import Counter
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import (StandardScaler, Normalizer, MinMaxScaler, MaxAbsScaler)

df_len = 69
generated_num=4000
data_dir = 'C:\\Users\\com\\Desktop\\SKADA_hack'
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
scaler_ = MinMaxScaler()
seed = 42
np.random.seed(seed)
random.seed(seed)

'#1 데이터 불러오기 ======================================================================================================'

train_df = pd.read_csv(os.path.join(data_dir, "train.csv"), index_col='Serial Number')
test_x = pd.read_csv(os.path.join(data_dir, "test_x.csv"), index_col='Serial Number')

train_df['TIMESTAMP'] = pd.to_datetime(train_df['TIMESTAMP'])
train_df['TIMESTAMP'] = train_df['TIMESTAMP'].map(lambda t: t.strftime('%Y-%m-%d %H:%M'))

test_x['TIMESTAMP'] = pd.to_datetime(test_x['TIMESTAMP'])
test_x['TIMESTAMP'] = test_x['TIMESTAMP'].map(lambda t: t.strftime('%Y-%m-%d %H:%M'))

# 컬럼 키 추출
serial_key = list(train_df.columns)[0]
feature_keys = list(train_df.columns)[4:-3]
ex = list(train_df.columns)[4:-3]
# train_df 변수의 Y 컬럼에는 각 측정 데이터 별 Y 값이 저장되어 있습니다.
train_x = train_df.drop(columns='Y')
# train_y.csv 파일에는 각 Serial Number 별 Y 값이 저장되어 있습니다.
train_y = pd.read_csv(os.path.join(data_dir, "train_y.csv"), index_col='Serial Number')


'#2 데이터 전처리 ========================================================================================================'

train_x.drop(columns='X1', inplace=True)
test_x.drop(columns='X1', inplace=True)

# 표준화를 위한 StandardScaler 객체 생성
scaler = StandardScaler()

# 학습 데이터에 대해 스케일러 학습 및 정규화
# fit_transform()을 사용하여 학습 데이터에 대해 학습과 변환을 동시에 수행
train_x[feature_keys] = scaler.fit_transform(train_df[feature_keys])

# 테스트 데이터에 대해 학습 데이터를 기반으로 정규화
test_x[feature_keys] = scaler.transform(test_x[feature_keys])

# 데이터를 index가 같은 컬럼 별로 분리해서 리스트에 저장합니다.
train_x_by_serial = [group[1] for group in train_x.groupby(train_x.index)]
test_x_by_serial = [group[1] for group in test_x.groupby(test_x.index)]

# TIMESTAMP 값을 기준으로 정렬합니다
train_x_by_serial = [group.sort_values('TIMESTAMP') for group in train_x_by_serial]
test_x_by_serial = [group.sort_values('TIMESTAMP') for group in test_x_by_serial]

# train_x_by_serial[2].index.unique().item()
#
# train_y.loc[54509]

'#3 데이터셋 생성 ========================================================================================================'

def train_test_split(Xs, ys, test_ratio=0.2):
    data_per_label = {}

    for x, y in zip(Xs, ys):
        label = y
        if label not in data_per_label:
            data_per_label[label] = []
        data_per_label[label].append((x, y))

    train = []
    test = []

    for label in data_per_label:
        data = data_per_label[label]
        n_test = int(len(data) * test_ratio)
        test += data[:n_test]
        train += data[n_test:]

    X_train, y_train = zip(*train)
    X_test, y_test = zip(*test)

    return X_train, X_test, y_train, y_test

X_train, X_val, y_train, y_val = train_test_split(train_x_by_serial, train_y['Y'], test_ratio=0.2)

# X data에서 Timestamp를 제거합니다.
X_train = [x.drop(columns='TIMESTAMP') for x in X_train]
X_val = [x.drop(columns='TIMESTAMP') for x in X_val]
X_test = [x.drop(columns='TIMESTAMP') for x in test_x_by_serial]

print("Train Data의 개수 :", len(X_train))
print("Validation Data의 개수 :", len(X_val))
print("Test Data의 개수 :", len(X_test))

def align_data(data, series_length):
    data_features = [x[feature_keys] for x in data]
    len_data = len(data_features)
    length_aligned_X = []
    for x in data_features:
        if len(x) >= series_length:
            length_aligned_X.append(x[:series_length])
        else:
            length_aligned_X.append(x.append([x.iloc[-1]] * (series_length - len(x))))
    return np.array(length_aligned_X).reshape(len_data, -1)



X_train = align_data(X_train, df_len)
X_val = align_data(X_val, df_len)
X_test = align_data(X_test, df_len)

y_train = np.array(y_train)
y_val = np.array(y_val)
# oversampling

'#Deepsmote train ======================================================='
Enc = model.Encoder_2().to(device)
Dec = model.Decoder_2().to(device)

trained_enc, trained_dec = tr.DeepSMOTE_train(X_train,y_train,128,device,0.001,Enc,Dec,30)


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
                                        Classifier_, device, 0.001, 40)

'#Test'
submission = pd.read_csv(os.path.join(data_dir, 'test_y.csv'), index_col='Serial Number')

test_x, serial_key, feature_keys = pre.read_csv(data_dir,'test_x.csv')
test_x = pre.scaling(test_x, feature_keys, df_len,scaler_)
test_x = np.array(test_x, dtype=np.float32).reshape(len(test_x), -1)  # (샘플 개수, signal_len, channel)

class Test_Custom_data(Dataset):
    def __init__(self,x_data):
        self.x_data = x_data.reshape(-1,1,897,1)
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

submission["Y"] = flat_pred_y
print(submission["Y"].mean())
print(tr_y.mean())
#
# submission['Y'] = flat_pred_y
#
# len(tr_y[tr_y==0])
# len(tr_y[tr_y==1])