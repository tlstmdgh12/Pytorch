import os
import glob
import csv
import pandas as pd
import numpy as np
import torch.nn as nn
import torch
from torch.utils.data import Dataset,DataLoader,random_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import KernelPCA
from matplotlib import pyplot as plt
from sklearn.cluster import DBSCAN
from scipy.signal import savgol_filter
from scipy import io
from sklearn.preprocessing import MinMaxScaler
torch.cuda.empty_cache() #gpu 캐시 데이터 삭제 - gpu out-of-memory 해결
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

x_path = 'C:\\Users\\com\\Desktop\\Hack\\data\\CNN\\x\\case1'      #case별 x path
y_path = 'C:\\Users\\com\\Desktop\\Hack\\data\\CNN\\y\\case1'      # plt할 data path / case_run 상위 폴더
epochs = 100

class Custom_data(Dataset):
    def __init__(self,x_data, y_data):
        self.x_data = torch.FloatTensor(x_data)         # FloatTensor = 32비트의 부동 소수점 꼴의 텐서 자료형
        self.x_data = self.x_data
        self.y_data = torch.LongTensor(y_data)          # LongTensor = 64비트의 부호 있는 정수 꼴의 텐서 자료형
        self.len = self.y_data.shape[0]

    def __getitem__(self, index):  # __getitem__ : 인스턴스 인덱스 접근 method
        return self.x_data[index], self.y_data[index]

    def __len__(self):  # __len__(self) : 인스턴스의 리스트 길이를 반환하는 함수
        return self.len
class RMSELoss(nn.Module):
    def __init__(self):
        super(RMSELoss,self).__init__()
        self.mse = nn.MSELoss()
        self.eps = 1e-7

    def forward(self,y,y_hat):
        return torch.sqrt(self.mse(y,y_hat) + self.eps)

class Encoder(nn.Module):
    def __init__(self):
        super(Encoder, self).__init__()

        self.features = nn.Sequential(

            # size 1024->256
            nn.Conv2d(in_channels=3, out_channels=64, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            # nn.BatchNorm2d(64),
            # nn.LeakyReLU(0.2, inplace=True),
            # nn.Tanh(),
            nn.ReLU(True),
            # nn.Dropout(0.3),
            nn.MaxPool2d(1, 2),

            #size 256->64
            nn.Conv2d(64,128,kernel_size=(4,1),stride=(2,1),padding=(1,0), bias=False),
            # nn.BatchNorm2d(128),
            # nn.LeakyReLU(0.2, inplace=True),
            # nn.Tanh(),
            nn.ReLU(True),
            # nn.Dropout(0.3),
            nn.MaxPool2d(1, 2),

            #size 64->16
            nn.Conv2d(128, 256, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            # nn.BatchNorm2d(256),
            # nn.LeakyReLU(0.2, inplace=True),
            # nn.Tanh(),
            nn.ReLU(True),
            # nn.Dropout(0.3),
            nn.MaxPool2d(1, 2),

            # size 16 -> 4
            nn.Conv2d(256, 512, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            # nn.BatchNorm2d(512),
            # nn.LeakyReLU(0.2, inplace=True),
            # nn.Tanh(),
            nn.ReLU(True),
            # nn.Dropout(0.3),
            nn.MaxPool2d(1, 2))

        # final layer is fully connected
        self.flatten = nn.Sequential(
            nn.Linear(4 * 512, 128),
            nn.ReLU(),

            nn.Linear(128,1))

    def forward(self, x):
         x = self.features(x)
         x = x.view(-1, 4 * 512)
         x = self.flatten(x)

         return x
def OneD_Data_trainloader(Train_X,Train_Y,Tr_batch_size,second):
    Train_X = Train_X.reshape(-1, 3, 1024, 1)  # (batch_size,channel,h,w)

    trainset = Custom_data(Train_X, Train_Y)
    Train_loader = DataLoader(trainset, batch_size=Tr_batch_size, shuffle=True)

    return Train_loader
def load_x(path):
    #
    # 데이터 상위 폴더로 경로 설정

    os.chdir(path)

    path = path + '\*'
    folder_list = glob.glob(path)  # case에 해당하는 run 8개 리스트
    case_run = []                  # 각 run의 공구별 csv 리스트

    for i in range(len(folder_list)):
        folder_path = folder_list[i] + '\*'
        # if glob.glob(folder_path).endswith('.csv'):
        case_run.append(glob.glob(folder_path))  # 각 폴더 별 csv파일 불러오기


    temEM = []
    sixteenREM = []
    sixEM = []
    eightEM = []

    for i in range(len(case_run)):

        for j in range(len(case_run[i])):

            tool_name = os.listdir(folder_list[i])[j]
            # tool_name = os.listdir(folder_list[0])[0]

            if '10EM' in tool_name:

                csv_path = case_run[i][j]
                # csv_path = case_run[2][0]

                if csv_path.endswith('.csv'):
                    f = open(csv_path, encoding='utf8')
                    reader = csv.reader(f)

                    csv_list = []

                    for read in reader:
                        csv_list.append(read)
                    f.close()

                    log_df = pd.DataFrame(csv_list)
                    len_ = len(log_df[0])
                    len_ = int(len_/2)

                    log_df_1 = log_df.iloc[int(len_/2)-512:int(len_/2)+512] #데이터의 timestamp 중앙을 기준으로 데이터를 지름
                    log_df_1 = log_df_1.to_numpy()

                    temEM.append(log_df_1)

            if '16REM' in tool_name:

                csv_path = case_run[i][j]
                # csv_path = case_run[2][0]

                if csv_path.endswith('.csv'):
                    f = open(csv_path, encoding='utf8')
                    reader = csv.reader(f)

                    csv_list = []

                    for read in reader:
                        csv_list.append(read)
                    f.close()

                    log_df = pd.DataFrame(csv_list)
                    len_ = len(log_df[0])
                    len_ = int(len_ / 2)

                    log_df_1 = log_df.iloc[int(len_ / 2) - 512:int(len_ / 2) + 512]  # 데이터의 timestamp 중앙을 기준으로 데이터를 지름
                    log_df_1 = log_df_1.to_numpy()

                    sixteenREM.append(log_df_1)

            if '6EM' in tool_name:

                csv_path = case_run[i][j]
                # csv_path = case_run[2][0]

                if csv_path.endswith('.csv'):
                    f = open(csv_path, encoding='utf8')
                    reader = csv.reader(f)

                    csv_list = []

                    for read in reader:
                        csv_list.append(read)
                    f.close()

                    log_df = pd.DataFrame(csv_list)
                    len_ = len(log_df[0])
                    len_ = int(len_ / 2)

                    log_df_1 = log_df.iloc[int(len_ / 2) - 512:int(len_ / 2) + 512]  # 데이터의 timestamp 중앙을 기준으로 데이터를 지름
                    log_df_1 = log_df_1.to_numpy()

                    sixEM.append(log_df_1)

            if '8EM' in tool_name:

                csv_path = case_run[i][j]
                # csv_path = case_run[2][0]

                if csv_path.endswith('.csv'):
                    f = open(csv_path, encoding='utf8')
                    reader = csv.reader(f)

                    csv_list = []

                    for read in reader:
                        csv_list.append(read)
                    f.close()

                    log_df = pd.DataFrame(csv_list)
                    len_ = len(log_df[0])
                    len_ = int(len_ / 2)

                    log_df_1 = log_df.iloc[int(len_ / 2) - 512:int(len_ / 2) + 512]  # 데이터의 timestamp 중앙을 기준으로 데이터를 지름
                    log_df_1 = log_df_1.to_numpy()

                    eightEM.append(log_df_1)

    tr_temEM = np.array(temEM,dtype=np.float64)
    sixteenREM = np.array(sixteenREM,dtype=np.float64)
    sixEM = np.array(sixEM,dtype=np.float64)
    eightEM = np.array(eightEM,dtype=np.float64)

    return tr_temEM, sixteenREM, sixEM, eightEM
def load_y(path):

    # 데이터 상위 폴더로 경로 설정

    os.chdir(y_path)

    path = y_path + '\*'
    folder_list = glob.glob(path)  # 폴더 리스트

    csv_path = folder_list[0]

    if csv_path.endswith('.csv'):
        f = open(csv_path, encoding='utf8')
        reader = csv.reader(f)

        csv_list = []

        for read in reader:
            csv_list.append(read)
        f.close()

        log_df = pd.DataFrame(csv_list)

        # if tool_type == '10EM':
        ten_em_y = log_df.iloc[[0,4,8,12,16,20,21,28]]  # 각각 C1, A1, A2
        ten_em_y = ten_em_y.to_numpy()

        # if tool_type == '16EM':
        sixteen_rem_y = log_df.iloc[[1,5,9,13,17,21,25,29]]  # 각각 C1, A1, A2
        sixteen_rem_y = sixteen_rem_y.to_numpy()

        # if tool_type == '6EM':
        six_em_y = log_df.iloc[[2, 6, 10, 14, 18, 22, 26, 30]]  # 각각 C1, A1, A2
        six_em_y = six_em_y.to_numpy()

        # if tool_type == '8EM':
        eight_em_y = log_df.iloc[[3, 7, 11, 15, 19, 23, 27, 31]]  # 각각 C1, A1, A2
        eight_em_y = eight_em_y.to_numpy()

        return ten_em_y,sixteen_rem_y,six_em_y,eight_em_y

ten_em_x, sixteen_rem_x, six_em_x, eight_em_x = load_x(x_path)
ten_em_y, sixteen_rem_y, six_em_y, eight_em_y = load_y(y_path)
ten_em_y, sixteen_rem_y, six_em_y, eight_em_y = ten_em_y.astype(np.float64), sixteen_rem_y.astype(np.float64), six_em_y.astype(np.float64), eight_em_y.astype(np.float64)

tr_x, te_x = ten_em_x[:7],ten_em_x[-1]
tr_y, te_y = ten_em_y[:7],ten_em_y[-1]



'#train'
train_loader = OneD_Data_trainloader(tr_x, tr_y, 2, 1)
Encoder = Encoder().to(device)
criterion = RMSELoss()
enc_optim = torch.optim.Adam(Encoder.parameters(), lr=0.0001)

for ep in range(epochs):
    RMSE = 0.0

    Encoder.train()

    for data in train_loader:

        # Encoder.zero_grad()  # zero_grad() : backpro 하기전에 gradients를 다시 zero로 setting
        x, y = data[0].to(device), data[1].to(device)  # x_shape = (batch,1,signal_len,1)
        # y_numpy = y.detach().cpu().numpy()
        break

        z = Encoder(x)

        rmse = criterion(z,y)
        rmse.backward()

        enc_optim.step()

        RMSE+=rmse.item() + x.size()

    RMSE = RMSE/ len(train_loader)

    if ep % 5 == 0:
        print('Epoch: {} \tRMSE: {:.3f} '.format(ep, RMSE))

torch.save(Encoder.state_dict(), f'C:/Users/com/Desktop/pytorch/model/save/weak_imbalance/DeepSMOTE/signal/encoder/bal_enc.pth')

model_path = 'C://Users//com//Desktop//pytorch//model//save//weak_imbalance//DeepSMOTE//signal//encoder//bal_enc.pth'




'#test'
Encoder.load_state_dict(torch.load(model_path), strict=False)
Encoder.eval()

te_x = te_x.reshape(-1,3,1024,1)
te_x = torch.Tensor(te_x)
te_x = te_x.to(device)
te_z = Encoder(te_x)


te_y = torch.Tensor(te_y)
te_y = te_y.to(device)

te_y_2 = te_y.reshape(-1,1)
te_rmse = criterion(te_z,te_y)
print(te_rmse)