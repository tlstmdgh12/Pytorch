import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset,DataLoader
from sklearn.neighbors import NearestNeighbors
import numpy as np
import action.Classification.signal.experiment.Standard_SMOTE as smote
import warnings
from sklearn.manifold import TSNE
import tqdm
import matplotlib.pyplot as plt
import MoCo.models as model
import MoCo.main_moco as moco
import model.structure.CNN as Cnn
import copy
import torch.optim as optim
import time
import model.structure.DeepSMOTE as Deep
import MoCo.models as model

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
warnings.filterwarnings(action='ignore') #userwarning 감추기
torch.cuda.empty_cache() #gpu 캐시 데이터 삭제 - gpu out-of-memory 해결

# class Args():
#     def __init__(self,exper_num):
#         model_path = 'C:\\Users\\com\\Desktop\\pytorch\\model\\save\\MoCo\\balance'
#         model = f'Imbal_{exper_num}.pth'
# Major_x, Major_y = load.ONE_sample_Read(Args.raw_data_path)[:mj_num]
class Args():
    raw_data_path = 'D:\\Data\\signal_data\\array\\normalization\\10240'


class AE_Custom_data(Dataset):
    def __init__(self,x):
        self.len = x.shape[0]
        self.x = x.reshape(-1,1,10240,1)
        self.x = torch.FloatTensor(self.x)

    def __getitem__(self, index):
        return self.x[index]

    def __len__(self):
        return self.len

def test(te_x,te_y,model_path,Enc_,plt_dir,plt_):
    testset = moco.Test_custom_data(te_x,te_y)

    Enc = model.Encoder().to(device)
    path = os.path.join(model_path,Enc_) # path = 모델 상위 폴더 + 하위 폴더 + 모델
    Enc.load_state_dict(torch.load(path, map_location=torch.device('cpu')))  # gpu에서 저장한 모델을 cpu에서 불러오기
    # model_q.load_state_dict(torch.load(f'C:/Users/com/Desktop/pytorch/model/save/MoCo/balance/moco_{exper_num+1}.pth', map_location=torch.device('cpu')))  # gpu에서 저장한 모델을 cpu에서 불러오기

    data = []
    targets = []

    for m in tqdm.tqdm(testset):
        target = m[1]
        # target = target.int()
        targets.append(target)
        x = m[0]                                            # x_shape : (1,28,28)
        x = x.view(1, *x.shape)                             # enc의 input에 맞게 x reshape
        x = x.to(device)                                    # 저장된 모델에 올리기 위해서 tensor를 gpu에 올림
        latent = Enc(x)                                 # latent shape = (1,128)
        data.append(latent.detach().cpu().numpy()[0])       # latent.data -> latent.detach랑 같은 효과

    ret = TSNE(n_components=2, random_state=0).fit_transform(data)

    plt.ioff()

    moco.show(testset, targets, ret)

    plt_path = os.path.join(plt_dir,plt_)

    plt.savefig(plt_path)
    plt.close()

def Oversamp(enc, dec, train_x, train_y, enc_type, dec_type, generated_num, k):
    train_x = np.concatenate([train_x[0], train_x[1], train_x[2]])
    train_x = train_x.reshape(train_x.shape[0], 1, -1, 1)

    train_y = np.concatenate([train_y[0], train_y[1], train_y[2]])

    # 모델 경로 설정
    model_path = 'C:\\Users\\com\\Desktop\\pytorch\\model\\save\\moco'

    enc_path = os.path.join(model_path, enc_type)
    dec_path = os.path.join(model_path, dec_type)

    # 모델의 가중치만 가져오기
    enc.load_state_dict(torch.load(enc_path), strict=False)
    dec.load_state_dict(torch.load(dec_path), strict=False)

    enc.eval()
    dec.eval()

    # 각 클래스별 데이터 갯수 확인
    labels = [0, 1, 2, 3, 4, 5, 6]
    label_num = []

    # 생성되는 x,y 저장0
    generated_x = []
    generated_y = []

    with torch.no_grad():
        for i in range(len(labels)):
            label = np.where(train_y == labels[i])
            num = len(label[0])
            label_num.append(num)

        for i in range(1, len(labels)):
            xclass, yclass = Deep.Get_minor_class(train_x, train_y, i)
            xclass = torch.Tensor(xclass)
            xclass = xclass.to(device)
            xclass = enc(xclass)
            xclass = xclass.detach().cpu().numpy()

            # n = (label_num[0] - label_num[i]) # 생성된 샘플 데이터와 원본 데이터를 합산한 데이터의 개수를 원본 major 갯수에 동일하게 하기 위해서
            n = generated_num  # 생성할 데이터 갯수

            xsamp, ysamp = Deep.G_SM1(xclass, yclass, k, n, i)
            ysamp = np.array(ysamp)

            '''to generate samples'''
            xsamp = torch.Tensor(xsamp)
            xsamp = xsamp.to(device)
            # xsamp = xsamp.view(xsamp.size()[0], xsamp.size()[1], 1, 1)
            # print(xsamp.size()) #torch.Size([10, 600, 1, 1])
            ximg = dec(xsamp)

            ximg = ximg.detach().cpu().numpy()
            generated_x.append(ximg)
            generated_y.append(ysamp)

    total_generated_x = np.vstack(generated_x)
    total_generated_y = np.hstack(generated_y)

    total_generated_x = total_generated_x.reshape(total_generated_x.shape[0], -1)
    train_x = train_x.reshape(train_x.shape[0], -1)

    sum_x = np.vstack((total_generated_x, train_x))
    sum_y = np.hstack((total_generated_y, train_y))

    return total_generated_x, total_generated_y

def Get_minor_class(train_x,train_y,c):
    x_class = train_x[train_y == c]  #x_class -> c랑 label이 같은 데이터에서 x 데이터 추출
    y_class = train_y[train_y == c]  #y_class -> c랑 label이 같은 데이터에서 y 데이터 추출

    return x_class, y_class
    # return xclass, yclass

def G_aug(X, y, k, n_to_sample, cl):
    # fitting the model
    nn = NearestNeighbors(n_neighbors=k, n_jobs=1)
    nn.fit(X)
    dist, ind = nn.kneighbors(X)

    # generating samples
    base_indices = np.random.choice(list(range(len(X))), n_to_sample)
    neighbor_indices = np.random.choice(list(range(1, k)), n_to_sample)

    X_base = X[base_indices]
    X_neighbor = X[ind[base_indices, neighbor_indices]]

    query = X_base + np.multiply(np.random.rand(n_to_sample, 1), X_neighbor - X_base)
    key = X_base + np.multiply(np.random.rand(n_to_sample, 1), X_neighbor - X_base)
    # use 10 as label because 0 to 9 real classes and 1 fake/smoted = 10
    return query, key


#원본 signal에서 smote
Enc = model.Encoder().to(device)
enc_2 = model.Encoder_v2().to(device)
Dec = model.Decoder().to(device)
model_k = copy.deepcopy(Enc)

model_path = 'C:\\Users\\com\\Desktop\\pytorch\\model\\save\\moco'  # model 상위 경로 / model은 한 폴더 전부 저장
model_ = 'mocov2_mi_z_ep40_w_1.pth'

path = os.path.join(model_path,model_)
Enc.load_state_dict(torch.load(path,map_location=torch.device('cpu')),strict = False)

for name, param in Enc.named_parameters():
    print(f'name:{name} param :{param}')

Enc_list = (list(Enc.modules()))
list_model = (list(enc_2.modules()))


Enc.classifier = nn.Sequential(*list(enc_2.classifier.children()[:2]))


list(enc_2.modules())

lincls = model.Latent_CNN().to(device)

a,b,Tr_x, Tr_y, Te_x, Te_y = moco.Data_load_2(4800,48,48*2)

query = []
key = []



import random