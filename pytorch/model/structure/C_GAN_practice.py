import torchvision.datasets as datasets
import os
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from torchvision import utils
import matplotlib.pyplot as plt
import numpy as np
import torch.nn as nn
import torch
import torch.nn.functional as F
import time
from torchvision.transforms.functional import to_pil_image

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

#데이터 경로
PATH='D:/Data/mnist'
os.makedirs(PATH, exist_ok=True)

# Transformation 정의
train_transform = transforms.Compose([transforms.ToTensor(),transforms.Normalize([0.5],[0.5]),])

# MNIST dataset 불러오기
train_ds = datasets.MNIST(PATH, train=True, transform=train_transform, download=True)

# 샘플 이미지 확인하기
img, label = train_ds.data, train_ds.targets

# 차원 추가
if len(img.shape) == 3:
    img = img.unsqueeze(1) # B*C*H*W

# 그리드 생성
img_grid = utils.make_grid(img[:40], nrow=8, padding=2)

def show(img):
    npimg = img.numpy()
    npimg_tr = npimg.transpose((1,2,0)) # [C,H,W] -> [H,W,C]
    plt.imshow(npimg_tr, interpolation='nearest')

show(img_grid)

# 데이터 로더 생성
train_dl = DataLoader(train_ds, batch_size=64, shuffle=True)

# 파라미터 설정
params = {'num_classes':10,
          'nz':100,
          'input_size':(1,28,28)}

# noise와 label을 결합하여 학습합니다..

class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.num_classes = 10 # 클래스 수, 10
        self.nz = 100 # 노이즈 수, 100
        self.input_size = (1,28,28) # (1,28,28)
        # noise와 label을 결합할 용도인 label embedding matrix를 생성합니다.
        self.label_emb = nn.Embedding(10, 10)

        label_emb = nn.Embedding(10, 10)

        self.gen = nn.Sequential(
            nn.Linear(self.nz + self.num_classes, 128),
            nn.LeakyReLU(0.2),
            nn.Linear(128,256),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(0.2),
            nn.Linear(256,512),
            nn.BatchNorm1d(512),
            nn.LeakyReLU(0.2),
            nn.Linear(512,1024),
            nn.BatchNorm1d(1024),
            nn.LeakyReLU(0.2),
            nn.Linear(1024,int(np.prod(self.input_size))), #int(np.prod(self.input_size)) -> 28*28=784
            nn.Tanh()
        )

    def forward(self, noise, labels):
        # noise와 label 결합
        gen_input = torch.cat((self.label_emb(labels),noise),-1)
        x = self.gen(gen_input)
        x = x.view(x.size(0), *self.input_size) #(16,1,28,28)
        return x

label_emb = nn.Embedding(10, 10)
x = torch.randn(16,100)
label = torch.randint(0,10,(16,))
x=x.cuda()
label=label.cuda()
a= torch.cat((label_emb(label),x),dim=1)

a_array = a.detach().numpy()

input_size=(1,28,28)
x_reshape=x.view(x.size(0),*input_size)

label_emb = nn.Embedding(10,10)
ex = label_emb(label)

dis_input = torch.cat((x.view(x.size(0),-1),label_emb(label)),-1)

gen_label = torch.randint(0,10,(32,)).to(device)

a=np.random.randint(0, 10, 32)
b=np.random.normal(0, 1, (32, 100))

onehot = torch.zeros(10, 10).scatter_(1, torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 8, 9]).view(10,1), 1)
fill = torch.zeros([10, 10, 28, 28])

for i in range(10):
    fill[i, i, :, :] = 1

fill_array = fill.detach().numpy()
test_y = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 8, 9]*10)
test_Gy = onehot[test_y]