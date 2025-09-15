import os
import torch
import numpy as np
from sklearn.neighbors import NearestNeighbors


def Get_minor_class(train_x,train_y,c):
    x_class = train_x[train_y == c]  #x_class -> c랑 label이 같은 데이터에서 x 데이터 추출
    y_class = train_y[train_y == c]  #y_class -> c랑 label이 같은 데이터에서 y 데이터 추출

    return x_class, y_class
    # return xclass, yclass
def G_SM1(X, y,k, n_to_sample, cl):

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


def Oversamp_z(Enc, Dec, trained_enc, trained_dec, tr_x, tr_y, device,generated_num):
    tr_x = tr_x.reshape(tr_x.shape[0], 1, -1, 1)

    Enc.load_state_dict(trained_enc)
    Dec.load_state_dict(trained_dec)

    Enc.eval()
    Dec.eval()

    # 각 클래스별 데이터 갯수 확인
    labels = [0, 1]
    label_num = []

    # 생성되는 x,y 저장0
    generated_x = []
    generated_y = []

    with torch.no_grad():
        for i in range(len(labels)):
            label = np.where(tr_y == labels[i])
            num = len(label[0])
            label_num.append(num)

        for i in range(1, len(labels)):
            xclass, yclass = Get_minor_class(tr_x, tr_y, i)
            xclass = torch.Tensor(xclass)
            xclass = xclass.to(device)
            xclass = Enc(xclass)
            xclass = xclass.detach().cpu().numpy()

            # n = (label_num[0] - label_num[i])  # 생성된 샘플 데이터와 원본 데이터를 합산한 데이터의 개수를 원본 major 갯수에 동일하게 하기 위해서
            n = generated_num  # 생성할 데이터 갯수

            xsamp, ysamp = G_SM1(xclass, yclass, 5, n, i)
            ysamp = np.array(ysamp)

            '''to generate samples'''
            xsamp = torch.Tensor(xsamp)
            xsamp = xsamp.to(device)
            # xsamp = xsamp.view(xsamp.size()[0], xsamp.size()[1], 1, 1)
            # print(xsamp.size()) #torch.Size([10, 600, 1, 1])
            ximg = Dec(xsamp)

            ximg = ximg.detach().cpu().numpy()
            generated_x.append(ximg)
            generated_y.append(ysamp)

    total_generated_x = np.vstack(generated_x)
    total_generated_y = np.hstack(generated_y)

    total_generated_x = total_generated_x.reshape(total_generated_x.shape[0], -1)
    tr_x = tr_x.reshape(tr_x.shape[0], -1)

    sum_x = np.vstack((total_generated_x, tr_x))
    sum_y = np.hstack((total_generated_y, tr_y))

    return sum_x, sum_y
