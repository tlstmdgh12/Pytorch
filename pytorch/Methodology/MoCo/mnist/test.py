import argparse
import torch
import os
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
import numpy as np
import tqdm
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
import MoCo.MoCo_mnist.models as models
import MoCo.main_moco as moco
import MoCo.models as model
import model.structure.DeepSMOTE as Deep
from sklearn.neighbors import NearestNeighbors
from sklearn.neighbors import KNeighborsClassifier
import model.structure.CNN as Cnn
from torch.utils.data import Dataset,DataLoader,random_split

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

' Setting =============================================================================================================='

model_path = 'D:\\mnist\\model'
plt_dir = 'D:\\mnist\\plot'
classes =  [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
classes_num = []
'=============================================================================================================='

class Lincls(nn.Module):
    def __init__(self):
        super(Lincls, self).__init__()

        self.lincls = nn.Sequential(
            nn.Linear(784, 256),
            nn.ReLU(),

            nn.Linear(256,64),
            nn.ReLU(),

            nn.Linear(64,10))


    def forward(self, x):
         x = self.lincls(x)
         return x

def Get_minor_class(train_x,train_y,c):
    x_class = train_x[train_y == c]  #x_class -> c랑 label이 같은 데이터에서 x 데이터 추출
    y_class = train_y[train_y == c]  #y_class -> c랑 label이 같은 데이터에서 y 데이터 추출

    return x_class, y_class
    # return xclass, yclass
def G_SM1(X, y, k, n_to_sample, cl):
    # fitting the model
    nn = NearestNeighbors(n_neighbors=k, n_jobs=1)
    nn.fit(X)
    dist, ind = nn.kneighbors(X)

    # generating samples
    base_indices = np.random.choice(list(range(len(X))), n_to_sample)
    neighbor_indices = np.random.choice(list(range(1, k)), n_to_sample)

    X_base = X[base_indices]
    X_neighbor = X[ind[base_indices, neighbor_indices]]

    samples = X_base + np.multiply(np.random.rand(n_to_sample, 1),
                                   X_neighbor - X_base)

    # use 10 as label because 0 to 9 real classes and 1 fake/smoted = 10
    return samples, [cl] * n_to_sample
def Generate_imbal(raw_datasets,classes,mj_class,imbal_ratio):
    all_x = []

    #loader에서 데이터 빼오는 부분
    for batch_idx, (data, target) in enumerate(raw_datasets):

        x = data[0]
        all_x.append(x)

    # all_x = torch.cat(all_x,0)
    all_x = torch.tensor([tensor.numpy() for tensor in all_x])
    labels = raw_datasets.targets[:]

    #빼온 데이터로 imbalance 상황 만드는 부분
    sum_mi_x = []
    sum_mi_labels = []

    for i in classes:
        if i == mj_class :
            # mj_sample_size = len(all_x[labels == i])
            mj_sample_size = int(len(all_x[labels == i])/50)

            mj_x = all_x[labels == i][:mj_sample_size]
            mj_labels = labels[labels== i][:mj_sample_size]

        else :
            mi_sample_size = int(mj_sample_size * imbal_ratio)

            len_data = len(labels[labels == i])
            shuffle = np.random.choice(len_data,mi_sample_size,replace=False)

            mi_x = all_x[labels== i][shuffle]
            mi_labels = labels[labels== i][shuffle]

            sum_mi_x.append(mi_x)
            sum_mi_labels.append(mi_labels)

    sum_mi_x = torch.cat(sum_mi_x, dim=0)
    sum_mi_labels = torch.cat(sum_mi_labels, dim=0)

    imbal_x = torch.cat([mj_x, sum_mi_x], dim=0)
    imbal_label = torch.cat([mj_labels, sum_mi_labels], dim=0)

    print('Samling Done')

    return imbal_x, imbal_label


transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))])

Te_mnist = datasets.MNIST('./', train=False, download=True, transform=transform)
Te_x, Te_y = Generate_imbal(Te_mnist,classes,0,1/2)
Te_x = Te_x.reshape(-1,784)


Tr_mnist = datasets.MNIST('./', train=True, download=True,transform=transform)

Tr_x, Tr_y = Generate_imbal(Tr_mnist,classes,0,1/2)
Tr_x = Tr_x.reshape(-1,784)

G_x, G_y = [], []

for i in range(len(classes)):
    label = np.where(Tr_y == classes[i])
    num = len(label[0])
    # classes_num.append(num)

for i in range(1, len(classes)):
    xclass, yclass = Get_minor_class(Tr_x, Tr_y, i)
    xsamp, ysamp = G_SM1(xclass, yclass, 5, 500, i)
    ysamp = np.array(ysamp)

    G_x.append(xsamp)
    G_y.append(ysamp)

All_G_x = np.vstack(G_x)
All_G_y = np.hstack(G_y)

# augmentation
Sum_Tr_x = np.concatenate((Tr_x, All_G_x))
Sum_Tr_y = np.concatenate((Tr_y, All_G_y))

Trainset = Cnn.Custom_data(Sum_Tr_x, Sum_Tr_y)
Train_loader = DataLoader(Trainset, batch_size=64, shuffle=True)

Testset = Cnn.Custom_data(Te_x, Te_y)
Test_loader = DataLoader(Testset, batch_size=32, shuffle=True)  # 기존 batch 32

lincls_ = Lincls().to(device)

confusion, precision, recall, f1 = Cnn.train_eval(Train_loader, Test_loader, lincls_, 1e-4, 30)

perform = [precision, recall, f1]

Perform_Result.append(perform)
Confusion_Result.append(confusion)
total_end_time = time.time() - exper_start_time
print('1회 실험 소요된 시간 ... : {:.2f}'.format(total_end_time))