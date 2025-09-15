import os
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import Dataset,DataLoader,random_split
from torchvision.transforms import ToTensor, ToPILImage
import matplotlib.pyplot as plt
from PIL import Image
import numpy as np
import copy
import warnings
import time
import MoCo.MoCo_mnist.models as models
import model.structure.DeepSMOTE as Deep
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
warnings.filterwarnings(action='ignore') #userwarning 감추기


class DuplicatedCompose():
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, img):
        totensor_ = ToTensor()
        img1 = img.copy()   # copy() = 말 그대로 copy 즉 img 복사함
        img2 = img.copy()

        for t in self.transforms:
            img1 = t(img1)  # copy 한 이미지를 transform 함
            img2 = t(img2)

        img = totensor_(img)
        return img, img1, img2
class MoCo_Mnist_Custom_Data(Dataset):
    def __init__(self, x_q, x_k, y_data):
        self.x_q = x_q.view(-1,1,28,28)
        self.x_k = x_k.view(-1,1,28,28)
        self.y_data = y_data

        self.y_len = self.y_data.shape[0]

    def __getitem__(self, index):
        x_ = [self.x_q[index], self.x_k[index]]
        return x_, self.y_data[index]

    def __len__(self):
        return self.y_len

'# Make class imbalance'
#only mi
def Generate_imbal(raw_datasets,classes,mj_class,imbal_ratio):
    all_x = []
    all_x_q = []
    all_x_k = []

    #loader에서 데이터 빼오는 부분
    for batch_idx, (data, target) in enumerate(raw_datasets):

        x = data[0]
        x_q = data[1]
        x_k = data[2]

        all_x.append(x)
        all_x_q.append(x_q)
        all_x_k.append(x_k)

    all_x = torch.cat(all_x,0)
    all_x_q = torch.cat(all_x_q,0)
    all_x_k = torch.cat(all_x_k,0)

    labels = raw_datasets.targets[:]

    #빼온 데이터로 imbalance 상황 만드는 부분
    sum_mi_x = []
    sum_mi_x_q = []
    sum_mi_x_k = []
    sum_mi_labels = []

    for i in classes:
        # mj_sample_size = int(mj_num)

        if i == mj_class :
            mj_sample_size = len(all_x[labels == i])

            mj_x = all_x[labels == i][:mj_sample_size]
            mj_x_q = all_x_q[labels== i][:mj_sample_size]
            mj_x_k = all_x_k[labels== i][:mj_sample_size]
            mj_labels = labels[labels== i][:mj_sample_size]

        else :
            len_data = len(labels[labels == i])
            mi_sample_size = int(len_data * imbal_ratio)

            np.random.seed(42)
            shuffle = np.random.choice(len_data,mi_sample_size, replace=False)

            mi_x = all_x[labels== i][shuffle]
            mi_x_q = all_x_q[labels== i][shuffle]
            mi_x_k = all_x_k[labels== i][shuffle]
            mi_labels = labels[labels== i][shuffle]

            sum_mi_x.append(mi_x)
            sum_mi_x_q.append(mi_x_q)
            sum_mi_x_k.append(mi_x_k)
            sum_mi_labels.append(mi_labels)

    #moco tr 용으로 x_q, x_k / oversampling 용으로 x, labels 사용
    sum_mi_x = torch.cat(sum_mi_x, dim=0)
    sum_mi_x_q = torch.cat(sum_mi_x_q, dim=0)
    sum_mi_x_k = torch.cat(sum_mi_x_k, dim=0)
    sum_mi_labels = torch.cat(sum_mi_labels, dim=0)

    # lincls tr용으로 imbal_x,imbal_label 사용 -> imbal_x imbal_label은 mj mi 전부 합친것
    imbal_x = torch.cat([mj_x, sum_mi_x], dim=0)
    imbal_x_q = torch.cat([mj_x_q, sum_mi_x_q], dim=0)
    imbal_x_k = torch.cat([mj_x_q, sum_mi_x_k], dim=0)
    imbal_label = torch.cat([mj_labels, sum_mi_labels], dim=0)

    print('Sampling Done')

    return sum_mi_x_q, sum_mi_x_k, sum_mi_x, sum_mi_labels, imbal_x, imbal_label
#mj + mi
def Generate_imbal_2(raw_datasets,classes,mj_class,imbal_ratio):
    all_x = []
    all_x_q = []
    all_x_k = []

    #loader에서 데이터 빼오는 부분
    for batch_idx, (data, target) in enumerate(raw_datasets):

        x = data[0]
        x_q = data[1]
        x_k = data[2]

        all_x.append(x)
        all_x_q.append(x_q)
        all_x_k.append(x_k)

    all_x = torch.cat(all_x,0)
    all_x_q = torch.cat(all_x_q,0)
    all_x_k = torch.cat(all_x_k,0)

    labels = raw_datasets.targets[:]

    #빼온 데이터로 imbalance 상황 만드는 부분
    sum_mi_x = []
    sum_mi_x_q = []
    sum_mi_x_k = []
    sum_mi_labels = []

    for i in classes:
        # mj_sample_size = int(mj_num)

        if i == mj_class :
            mj_sample_size = len(all_x[labels == i])

            mj_x = all_x[labels == i][:mj_sample_size]
            mj_x_q = all_x_q[labels== i][:mj_sample_size]
            mj_x_k = all_x_k[labels== i][:mj_sample_size]
            mj_labels = labels[labels== i][:mj_sample_size]

        else :

            len_data = len(labels[labels == i])
            mi_sample_size = int(len_data * imbal_ratio)

            np.random.seed(42)
            shuffle = np.random.choice(len_data,mi_sample_size, replace=False)

            mi_x = all_x[labels== i][shuffle]
            mi_x_q = all_x_q[labels== i][shuffle]
            mi_x_k = all_x_k[labels== i][shuffle]
            mi_labels = labels[labels== i][shuffle]

            sum_mi_x.append(mi_x)
            sum_mi_x_q.append(mi_x_q)
            sum_mi_x_k.append(mi_x_k)
            sum_mi_labels.append(mi_labels)

    #moco tr 용으로 x_q, x_k / oversampling 용으로 x, labels 사용
    sum_mi_x = torch.cat(sum_mi_x, dim=0)
    sum_mi_x_q = torch.cat(sum_mi_x_q, dim=0)
    sum_mi_x_k = torch.cat(sum_mi_x_k, dim=0)
    sum_mi_labels = torch.cat(sum_mi_labels, dim=0)

    # lincls tr용으로 imbal_x,imbal_label 사용
    imbal_x = torch.cat([mj_x, sum_mi_x], dim=0)
    imbal_x_q = torch.cat([mj_x_q, sum_mi_x_q], dim=0)
    imbal_x_k = torch.cat([mj_x_q, sum_mi_x_k], dim=0)
    imbal_label = torch.cat([mj_labels, sum_mi_labels], dim=0)

    print('Sampling Done')

    return imbal_x_q, imbal_x_k,imbal_label, imbal_x, imbal_label


def Generate_imbal_testset(raw_datasets,classes,mj_class,imbal_ratio):
    all_x = []

    #loader에서 데이터 빼오는 부분
    for batch_idx, (data, target) in enumerate(raw_datasets):

        x = data[0]

        all_x.append(x)

    all_x = torch.cat(all_x,0)

    labels = raw_datasets.targets[:]

    #빼온 데이터로 imbalance 상황 만드는 부분
    sum_mi_x = []
    sum_mi_labels = []

    for i in classes:
        if i == mj_class :
            mj_sample_size = len(all_x[labels == i])

            mj_x = all_x[labels == i][:mj_sample_size]
            mj_labels = labels[labels== i][:mj_sample_size]

        else :
            len_data = len(labels[labels == i])
            mi_sample_size = int(len_data * imbal_ratio)

            np.random.seed(42)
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
def Generate_imbal_testset_bal(raw_datasets,classes,mj_class,te_num):
    all_x = []

    #loader에서 데이터 빼오는 부분
    for batch_idx, (data, target) in enumerate(raw_datasets):

        x = data[0]

        all_x.append(x)

    all_x = torch.cat(all_x,0)

    labels = raw_datasets.targets[:]

    #빼온 데이터로 imbalance 상황 만드는 부분

    sum_mi_x = []
    sum_mi_labels = []

    for i in classes:
        if i == mj_class :

            len_data = len(all_x[labels == i])
            mj_sample_size = te_num

            np.random.seed(42)
            shuffle = np.random.choice(len_data, mj_sample_size, replace=False)

            mj_x = all_x[labels == i][shuffle]
            mj_labels = labels[labels== i][shuffle]

        else :
            len_data = len(all_x[labels == i])
            mi_sample_size = te_num

            np.random.seed(42)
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

'# About moco train'
def momentum_update(model_q, model_k, beta=0.999):
    param_k = model_k.state_dict()
    param_q = model_q.named_parameters()
    for n, q in param_q:
        if n in param_k:
            param_k[n].data.copy_(beta * param_k[n].data + (1 - beta) * q.data)
    model_k.load_state_dict(param_k)
def queue_data(data, k):
    return torch.cat([data, k], dim=0)
def dequeue_data(data, K):
    if len(data) > K:
        return data[-K:]
    else:
        return data
def initialize_queue(model_k, device, train_loader, K):
    queue = torch.zeros((0, 128), dtype=torch.float)        #queue_size = (0, latent_size)
    queue = queue.to(device)

    for batch_idx, (data, target) in enumerate(train_loader):
        if batch_idx >=1:
            x_k = data[1]
            x_k = x_k.to(device)
            k = model_k(x_k)
            k = k.detach()
            queue = queue_data(queue, k)
            queue = dequeue_data(queue, K)

    return queue
def train(model_q, model_k, device, train_loader, queue, optimizer,epoch, K, temp=0.07):
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50, eta_min=0)

    total_start_time = time.time()

    model_q.train()
    total_loss = 0

    for batch_idx, (data, target) in enumerate(train_loader):
        x_q = data[0]
        x_k = data[1]

        x_q, x_k = x_q.to(device), x_k.to(device)
        q = model_q(x_q)
        k = model_k(x_k)
        k = k.detach()

        N = data[0].shape[0]
        K = queue.shape[0]
        l_pos = torch.bmm(q.view(N, 1, -1), k.view(N, -1, 1))
        l_neg = torch.mm(q.view(N, -1), queue.T.view(-1, K))

        logits = torch.cat([l_pos.view(N, 1), l_neg], dim=1)

        labels = torch.zeros(N, dtype=torch.long)
        labels = labels.to(device)

        cross_entropy_loss = nn.CrossEntropyLoss()
        loss = cross_entropy_loss(logits / temp, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # total_loss += loss.item()
        total_loss += loss.item()*x_q.size(0)

        momentum_update(model_q, model_k)

        queue = queue_data(queue, k)
        queue = dequeue_data(queue,K)

    scheduler.step()    #scheduler는 epoch마다 step!

    # total_loss /= len(train_loader.dataset)
    total_loss /= len(train_loader)

    print('MoCo_mnist Epoch: {} \tLoss: {:.3f}'.format(epoch, total_loss))

'# Plt'
def show(mnist, targets, ret):
    target_ids = range(len(set(targets)))

    colors = ['r', 'g', 'b', 'c', 'm', 'y', 'k', 'violet', 'orange', 'purple']

    plt.figure(figsize=(12, 10),dpi=300)

    ax = plt.subplot(aspect='equal')
    for label in set(targets):
        idx = np.where(np.array(targets) == label)[0]
        plt.scatter(ret[idx, 0], ret[idx, 1], c=colors[label], label=label,s=10,alpha = 0.7)

    plt.legend()
    # plt.show()

'# Oversampling'
def Latent_Oversamp(enc,train_x,train_y,enc_type,generated_num,k):

    train_x = train_x.reshape(train_x.shape[0],1,28,28)

    #모델 경로 설정
    model_path = 'D:\\MoCo\\mnist\\model'
    enc_path = os.path.join(model_path, enc_type)

    #모델의 가중치만 가져오기
    enc.load_state_dict(torch.load(enc_path), strict=False)

    enc.eval()

    #각 클래스별 데이터 갯수 확인
    labels = [0,1,2,3,4,5,6,7,8,9]
    label_num = []

    #생성되는 x,y 저장0
    generated_x = []
    generated_y = []

    with torch.no_grad():
        for i in range(len(labels)):
            label = np.where(train_y == labels[i])
            num = len(label[0])
            label_num.append(num)

        for i in range(len(labels)):
            if label_num[i] > 0 :
                xclass, yclass = Deep.Get_minor_class(train_x,train_y,i)
                xclass = torch.Tensor(xclass)
                xclass = xclass.to(device)
                xclass = enc(xclass)
                xclass = xclass.detach().cpu().numpy()

                n = generated_num # 생성할 데이터 갯수

                xsamp, ysamp = Deep.G_SM1(xclass, yclass, k, n, i)
                ysamp = np.array(ysamp)

                generated_x.append(xsamp)
                generated_y.append(ysamp)

    total_generated_x = np.vstack(generated_x)
    total_generated_y = np.hstack(generated_y)

    total_generated_x = total_generated_x.reshape(total_generated_x.shape[0], -1)

    return total_generated_x,total_generated_y
# 실험 ==================================================================================================================

# transform = DuplicatedCompose([
#         transforms.RandomRotation(20),
#         transforms.RandomResizedCrop(28, scale=(0.9, 1.1), ratio=(0.9, 1.1), interpolation=2),
#         transforms.ToTensor(),
#         transforms.Normalize((0.1307,), (0.3081,))])
# train_mnist = datasets.MNIST('D:/mnist/train/', train=True, download=True, transform=transform)
#
# imbal_x_q,imbal_x_k,imbal_label = Generate_imbal(train_mnist)
#
# Moco_trainset = MoCo_Mnist_Custom_Data(imbal_x_q,imbal_x_k,imbal_label)
# Moco_Train_loader = DataLoader(Moco_trainset, batch_size=batch_, shuffle=True)
#
#
# model_q = models.Encoder().to(device)
# model_k = copy.deepcopy(model_q)  # model_q 복사
# optimizer = optim.Adam(model_q.parameters(), lr=0.0001, weight_decay=0.0001)  # weight_decay = overfitting 방지용
#
# queue = initialize_queue(model_k, device, Moco_Train_loader)
#
# # moco train
# for epoch in range(1, epochs + 1):
#     total_start_time = time.time()
#
#     train(model_q, model_k, device, Moco_Train_loader, queue, optimizer, epoch)
#
#     total_test_time = time.time() - total_start_time
#     print('실험 1회에 소요된 시간 ... : {:.2f}'.format(total_test_time))
#
#
# os.makedirs(out_dir, exist_ok=True)
# torch.save(model_q.state_dict(), os.path.join(out_dir, 'Imbal_model.pth'))

'# Obtain latent z(tr_z, te_z)'
def Latent_tr(tr_x, enc, enc_type):
    tr_x = tr_x.reshape(tr_x.shape[0], 1, 28, 28)

    model_path  = 'D:\\MoCo\\mnist\\model'
    enc_path = os.path.join(model_path, enc_type)

    # 모델의 가중치만 가져오기
    enc.load_state_dict(torch.load(enc_path), strict=False)
    enc.eval()

    with torch.no_grad():
            tr_x = torch.Tensor(tr_x)
            tr_x = tr_x.to(device)
            tr_z = enc(tr_x)
            tr_z = tr_z.detach().cpu().numpy()

    return tr_z
def Latent_te(te_x, enc, enc_type):

    te_x = te_x.reshape(te_x.shape[0], 1, 28, 28)

    model_path = 'D:\\MoCo\\mnist\\model'
    enc_path = os.path.join(model_path, enc_type)

    # 모델의 가중치만 가져오기
    enc.load_state_dict(torch.load(enc_path), strict=False)
    enc.eval()

    with torch.no_grad():
        te_x = torch.Tensor(te_x)
        te_x = te_x.to(device)
        te_z = enc(te_x)
        te_z = te_z.detach().cpu().numpy()

    return te_z


# if __name__ == '__main__' :
#
#





