import numpy as np
import os
import torch
from sklearn.neighbors import NearestNeighbors


"""
Oversampling technique, data generate 관련
"""


# technique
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
def Oversamp_z(model_path, enc,train_x,train_y,enc_type,device,generated_num,k):

    '#기존 - 23.12.12'
    # train_x = np.concatenate([train_x[1],train_x[2]])
    # train_x = train_x.reshape(train_x.shape[0],1,-1,1)
    #
    # train_y = np.concatenate([train_y[1],train_y[2]])
    #
    '#수정 - 23.12.12'
    train_x = np.concatenate([train_x[0],train_x[1],train_x[2]])
    train_x = train_x.reshape(train_x.shape[0],1,-1,1)

    train_y = np.concatenate([train_y[0],train_y[1],train_y[2]])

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

            n = generated_num  # 생성할 데이터 갯수

            xsamp, ysamp = G_SM1(xclass, yclass, k, n, i)
            ysamp = np.array(ysamp)

            generated_x.append(xsamp)
            generated_y.append(ysamp)

    total_generated_x = np.vstack(generated_x)
    total_generated_y = np.hstack(generated_y)

    total_generated_x = total_generated_x.reshape(total_generated_x.shape[0], -1)

    return total_generated_x,total_generated_y

# latent z 구하기
def Tr_z(tr_x, model_path, model_, model_type, device):

    tr_x = np.concatenate([tr_x[0], tr_x[1], tr_x[2]])
    tr_x = tr_x.reshape(tr_x.shape[0], 1, -1, 1)

    total_tr_x = [tr_x[:800],tr_x[800:800*2],tr_x[800*2:800*3],tr_x[800*3:800*4],tr_x[800*4:]]

    total_tr_z =[]

    enc_path = os.path.join(model_path, model_type)

    # 모델의 가중치만 가져오기
    model_.load_state_dict(torch.load(enc_path), strict=False)

    model_.eval()

    with torch.no_grad():
        for i in total_tr_x:
            x = torch.Tensor(i)
            x = x.to(device)
            tr_z = model_(x)
            tr_z = tr_z.detach().cpu().numpy()
            total_tr_z.append(tr_z)

    total_tr_z_2 = np.vstack([total_tr_z[0],total_tr_z[1],total_tr_z[2],total_tr_z[3],total_tr_z[4]])

    return total_tr_z_2
def Te_z(te_x, model_path, model_, model_type, device):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    te_x = te_x.reshape(te_x.shape[0], 1, -1, 1)

    enc_path = os.path.join(model_path, model_type)

    # 모델의 가중치만 가져오기
    model_.load_state_dict(torch.load(enc_path), strict=False)

    model_.eval()

    total_te_x = [te_x[:700],te_x[700:700*2],te_x[700*2:]]

    total_te_z = []

    with torch.no_grad():
        for i in total_te_x:
            te_x = torch.Tensor(i)
            te_x = te_x.to(device)
            te_z = model_(te_x)
            te_z = te_z.detach().cpu().numpy()
            total_te_z.append(te_z)

    total_te_z_2 = np.vstack([total_te_z[0],total_te_z[1],total_te_z[2]])

    return total_te_z_2

