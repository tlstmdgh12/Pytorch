import os
import pandas as pd
import numpy as np
import torch
import gc
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import f1_score
from torch.utils.data import (Dataset)

torch.cuda.empty_cache() # gpu 캐시 데이터 삭제 - gpu out-of-memory 해결

scaler = StandardScaler()
data_path = 'C:\\Users\\com\\Desktop\\SKADA_hack'
series_length = 64
data_dir = 'C:\\Users\\com\\Desktop\\SKADA_hack'
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# 재현성 확보를 위해 시드값을 고정합니다.
seed = 42
np.random.seed(seed)

'#1 데이터 불러오기 ======================================================================================================'

train_df = pd.read_csv(os.path.join(data_dir, "train.csv"), index_col='Serial Number')
train_df['TIMESTAMP'] = pd.to_datetime(train_df['TIMESTAMP'])
train_df['TIMESTAMP'] = train_df['TIMESTAMP'].map(lambda t: t.strftime('%Y-%m-%d %H:%M'))

test_x = pd.read_csv(os.path.join(data_dir, "test_x.csv"), index_col='Serial Number')
test_x['TIMESTAMP'] = pd.to_datetime(test_x['TIMESTAMP'])
test_x['TIMESTAMP'] = test_x['TIMESTAMP'].map(lambda t: t.strftime('%Y-%m-%d %H:%M'))

# 컬럼 키 추출
serial_key = list(train_df.columns)[0]
feature_keys = list(train_df.columns)[2:-1]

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
train_x[feature_keys] = scaler.fit_transform(train_x[feature_keys])

# 테스트 데이터에 대해 학습 데이터를 기반으로 정규화
test_x[feature_keys] = scaler.transform(test_x[feature_keys])

# 데이터를 index가 같은 컬럼 별로 분리해서 리스트에 저장합니다.
train_x_by_serial = [group[1] for group in train_x.groupby(train_x.index)]
test_x_by_serial = [group[1] for group in test_x.groupby(test_x.index)]

# TIMESTAMP 값을 기준으로 정렬합니다
train_x_by_serial = [group.sort_values('TIMESTAMP') for group in train_x_by_serial]
test_x_by_serial = [group.sort_values('TIMESTAMP') for group in test_x_by_serial]

train_x_by_serial = [x.drop(columns='TIMESTAMP') for x in train_x_by_serial]
test_x_by_serial = [x.drop(columns='TIMESTAMP') for x in test_x_by_serial]


# list 안의 df의 길이 통일
def adjusted_df(list_, df_len):
    adjusted = []

    for df in list_:
        if len(df) > df_len:
            adjusted.append(df[:df_len])
        else:
            adjusted.append(df.append([df.iloc[-1]] * (df_len - len(df))))

    return adjusted

adjust_train = adjusted_df(train_x_by_serial,series_length)

del (train_df, train_x)
gc.collect()

del (train_x_by_serial)
gc.collect()

# adjust_train_x = adjust_train[:100]

np_adjust_tr_x = np.array(adjust_train, dtype=np.float32).reshape(-1, series_length, 17) # (샘플 개수, signal_len, channel)

# adjust_train_y = train_y[:100]
np_adjust_tr_y = np.array(train_y, dtype=np.int64).reshape(-1,)


'# 모델'
class Custom_data(Dataset):
    def __init__(self,x_data, y_data):
        self.x_data = x_data.reshape(-1,17,64,1)
        self.x_data = torch.FloatTensor(self.x_data)    # FloatTensor = 32비트의 부동 소수점 꼴의 텐서 자료형
        self.y_data = torch.LongTensor(y_data)          # LongTensor = 64비트의 부호 있는 정수 꼴의 텐서 자료형
        self.len = self.y_data.shape[0]

    def __getitem__(self, index):                       # __getitem__ : 인스턴스 인덱스 접근 method
        return self.x_data[index],self.y_data[index]

    def __len__(self):                                  # __len__(self) : 인스턴스의 리스트 길이를 반환하는 함수
        return self.len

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
    for x in data_featureis:
        if len(x) >= seres_length:
            length_aligned_X.append(x[:series_length])
        else:
            length_aligned_X.append(x.append([x.iloc[-1]] * (series_length - len(x))))
    return np.array(length_aligned_X).reshape(len_data, -1)

series_length = 60

X_train = align_data(X_train, series_length)
X_val = align_data(X_val, series_length)
X_test = align_data(X_test, series_length)

y_train = np.array(y_train)
y_val = np.array(y_val)

'#4 모델 학습 ==========================================================================================================='

# Scikit-learn을 활용해서 시계열 데이터 분류 모델을 학습합니다.
# RandomForestClassifier 객체 생성
clf = DecisionTreeClassifier(random_state=42)

# 학습 데이터에 대해 학습
clf.fit(X_train, y_train)

# 검증 데이터에 대해 예측
y_val_pred = clf.predict(X_val)

# 검증 데이터에 대한 F1 Score 계산
f1 = f1_score(y_val, y_val_pred, average='macro')

print(f'검증 데이터에 대한 F1 Score: {f1:.4f}')

'#5 모델 평가 및 결과 저장 ================================================================================================='

submission = pd.read_csv(os.path.join(data_dir, "test_y.csv"), index_col='Serial Number')

# 테스트 데이터에 대해 예측하고, 결과를 저장합니다.
y_test_pred = clf.predict(X_test)
submission["Y"] = y_test_pred
submission.to_csv("submission.csv", index_label='Serial Number')

submission = pd.read_csv("submission.csv", index_col='Serial Number')
submission

# 예측 결과 중 1의 비율을 계산하고, 학습용 데이터의 비율과 비교합니다.
print(submission["Y"].mean())
print(train_y.mean())


# list안의 개별 df의 길이를 반환
def list_unique(list_):

    row_counts = [len(df) for df in list_]

    row_counts_df = pd.DataFrame(row_counts)
    print(row_counts_df.value_counts())
