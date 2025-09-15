import os
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from PIL import Image
import numpy as np
import copy
import warnings
import time
import MoCo.MoCo_mnist.models as models
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
warnings.filterwarnings(action='ignore') #userwarning 감추기

class DuplicatedCompose():
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, img):
        img1 = img.copy()   # .copy() = 말 그대로 copy 즉 img 복사함
        img2 = img.copy()

        for t in self.transforms:
            img1 = t(img1)  # copy 한 이미지를 transform 함
            img2 = t(img2)

        return img1, img2

def momentum_update(model_q, model_k, beta=0.999):
    param_k = model_k.state_dict()
    param_q = model_q.named_parameters()
    for n, q in param_q:
        if n in param_k:
            param_k[n].data.copy_(beta * param_k[n].data + (1 - beta) * q.data)
    model_k.load_state_dict(param_k)

def queue_data(data, k):
    return torch.cat([data, k], dim=0)

def dequeue_data(data, K=4096):
    if len(data) > K:
        return data[-K:]
    else:
        return data

def initialize_queue(model_k, device, train_loader):
    '초기에 빈 queue(dictionary)를 채워주는 함수'

    queue = torch.zeros((0, 128), dtype=torch.float)
    queue = queue.to(device)

    for batch_idx, (data, target) in enumerate(train_loader):
        x_k = data[1]   # data[0] = x_query / data[1] = x_key
        x_k = x_k.to(device)
        k = model_k(x_k)
        k = k.detach()  # 연산 안함 -> model의 gradient 고정
        queue = queue_data(queue, k)
        queue = dequeue_data(queue, K=4096)

    return queue

def train(model_q, model_k, device, train_loader, queue, optimizer, epoch, temp=0.07):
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

        total_loss += loss.item()

        momentum_update(model_q, model_k)

        queue = queue_data(queue, k)
        queue = dequeue_data(queue)

    total_loss /= len(train_loader.dataset)

    print('Train Epoch: {} \tLoss: {:.6f}'.format(epoch, total_loss))


# Setting ===============================================================================================================
if __name__ == '__main__' :

    batch_size = 128
    epochs = 50
    out_dir = 'D:/mnist/model'
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    kwargs = {'num_workers': 0, 'pin_memory': True}
    # use_cuda = not args.no_cuda and torch.cuda.is_available()

    transform = DuplicatedCompose([
        transforms.RandomRotation(20),
        transforms.RandomResizedCrop(28, scale=(0.9, 1.1), ratio=(0.9, 1.1), interpolation=2),
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))])

    train_mnist = datasets.MNIST('D:/mnist/train/', train=True, download=True, transform=transform)
    test_mnist = datasets.MNIST('D:/mnist/test/', train=False, download=True, transform=transform)

    train_loader = torch.utils.data.DataLoader(train_mnist, batch_size=batch_size, shuffle=True, **kwargs)
    test_loader = torch.utils.data.DataLoader(test_mnist, batch_size=batch_size, shuffle=True, **kwargs)


    model_q = models.Encoder().to(device)
    model_k = copy.deepcopy(model_q)  # model_q 복사
    optimizer = optim.SGD(model_q.parameters(), lr=0.001, weight_decay=0.0001)  # weight_decay = overfitting 방지용

    queue = initialize_queue(model_k, device, train_loader)

    # Train ================================================================================================================

    for epoch in range(1, epochs + 1):
        total_start_time = time.time()

        train(model_q, model_k, device, train_loader, queue, optimizer, epoch)

        total_test_time = time.time() - total_start_time
        print('실험 1회에 소요된 시간 ... : {:.2f}'.format(total_test_time))


    os.makedirs(out_dir, exist_ok=True)
    torch.save(model_q.state_dict(), os.path.join(out_dir, 'model.pth'))


    # code test =============================================================================================================

    ex = train_loader.dataset

    queue = torch.zeros((0, 128), dtype=torch.float)
    queue = queue.to(device)

    for data,target in train_mnist:
        minst_x = data
        break


    for batch_idx, (data, target) in enumerate(train_loader):

        mnist_loader = data

        break


