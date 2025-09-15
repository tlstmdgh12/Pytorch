import numpy as np
import os
import torch
from sklearn.neighbors import NearestNeighbors

"""
Oversampling technique, data generate 관련
"""


def Get_minor_class(train_x,train_y,c):
    x_class = train_x[train_y == c]  #x_class -> c랑 label이 같은 데이터에서 x 데이터 추출
    y_class = train_y[train_y == c]  #y_class -> c랑 label이 같은 데이터에서 y 데이터 추출

    return x_class, y_class
    # return xclass, yclass
def G_SM1(X, y, k, n_to_sample, cl):

    # fitting the model
    nn = NearestNeighbors(n_neighbors=k, n_jobs=1)
    nn.fit(X) # x의 input으로 xclass 들어감
    dist, ind = nn.kneighbors(X)

    # generating samples
    base_indices = np.random.choice(list(range(len(X))), n_to_sample)
    neighbor_indices = np.random.choice(list(range(1, k)), n_to_sample)

    X_base = X[base_indices]
    X_neighbor = X[ind[base_indices, neighbor_indices]]

    samples = X_base + np.multiply(np.random.rand(n_to_sample, 1),X_neighbor - X_base)

    # use 10 as label because 0 to 9 real classes and 1 fake/smoted = 10
    return samples, [cl] * n_to_sample

def Oversamp_z(enc,train_x,train_y,model_path,enc_type,device,generated_num,k):

    train_x = train_x.reshape(train_x.shape[0],1,-1,1)

    #모델 경로 설정
    enc_path = os.path.join(model_path, enc_type)

    #모델의 가중치만 가져오기
    enc.load_state_dict(torch.load(enc_path), strict=False)

    enc.eval()

    #각 클래스별 데이터 갯수 확인
    labels = [0,1,2,3,4,5,6]
    label_num = []

    #생성되는 x,y 저장0
    generated_x = []
    generated_y = []

    with torch.no_grad():
        for i in range(len(labels)):
            label = np.where(train_y == labels[i])
            num = len(label[0])
            label_num.append(num)

        '# range(1, len(labels)인 이유 -> 0번째는 mj이기 때문에 0번째 빼고 oversampling하기 위해서'
        for i in range(1,len(labels)):
            xclass, yclass = Get_minor_class(train_x,train_y,i)
            xclass = torch.Tensor(xclass)
            xclass = xclass.to(device)
            xclass = enc(xclass)
            xclass = xclass.detach().cpu().numpy()

            n = generated_num #생성할 데이터 갯수

            xsamp, ysamp = G_SM1(xclass, yclass, k, n, i)
            ysamp = np.array(ysamp)

            generated_x.append(xsamp)
            generated_y.append(ysamp)

    total_generated_x = np.vstack(generated_x)
    total_generated_y = np.hstack(generated_y)

    total_generated_x = total_generated_x.reshape(total_generated_x.shape[0], -1)

    return total_generated_x,total_generated_y

def Tr_z(tr_x, model_path, enc, enc_type, device):
    # tr_x = np.concatenate([tr_x[0], tr_x[1], tr_x[2]])
    tr_x = tr_x.reshape(tr_x.shape[0], 1, -1, 1)

    enc_path = os.path.join(model_path, enc_type)

    # 모델의 가중치만 가져오기
    enc.load_state_dict(torch.load(enc_path), strict=False)
    enc.eval()

    total_tr_z =[]

    with torch.no_grad():
        x = torch.Tensor(tr_x)
        x = x.to(device)
        tr_z = enc(x)
        tr_z = tr_z.detach().cpu().numpy()
        total_tr_z.append(tr_z)

    total_tr_z = np.array(total_tr_z)
    total_tr_z = total_tr_z.reshape(-1,100)

    return total_tr_z
def Te_z(te_x, model_path, enc, enc_type, device):

    te_x = te_x.reshape(te_x.shape[0], 1, -1, 1)

    enc_path = os.path.join(model_path, enc_type)

    # 모델의 가중치만 가져오기
    enc.load_state_dict(torch.load(enc_path), strict=False)
    enc.eval()

    total_te_z = []

    with torch.no_grad():
        te_x = torch.Tensor(te_x)
        te_x = te_x.to(device)
        te_z = enc(te_x)
        te_z = te_z.detach().cpu().numpy()
        total_te_z.append(te_z)

    total_te_z = np.array(total_te_z)
    total_te_z = total_te_z.reshape(-1,100)

    return total_te_z

