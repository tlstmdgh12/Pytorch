import torch
import torch.nn as nn
from torch.utils.data import TensorDataset
import numpy as np
from sklearn.neighbors import NearestNeighbors
from torchsummary import summary


def weights_init(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find('BatchNorm') != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant(m.bias.data, 0)

'## 1D Structure(Batch_size, channel_size, lengh)------------------------------------------------------------------------'


class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        # branch x: 입력 shape [batch, 100, 1] → 출력 shape [batch, 128, 256]
        self.layer_x = nn.Sequential(
            # 1. [batch, 100, 1] → [batch, 256, 128]
            nn.ConvTranspose1d(100, 256, kernel_size=128, stride=1, padding=0, bias=False),
            nn.ReLU(True),
            # 2. [batch, 256, 128] → [batch, 128, 256]
            nn.ConvTranspose1d(256, 128, kernel_size=4, stride=2, padding=1, bias=False),
            nn.ReLU(True)
        )
        # branch y: 입력 shape [batch, 7, 1] → 출력 shape [batch, 128, 256]
        self.layer_y = nn.Sequential(
            nn.ConvTranspose1d(7, 256, kernel_size=128, stride=1, padding=0, bias=False),
            nn.ReLU(True),
            nn.ConvTranspose1d(256, 128, kernel_size=4, stride=2, padding=1, bias=False),
            nn.ReLU(True)
        )
        # 합친 후: 입력 shape [batch, 256, 256] → 최종 출력 [batch, 1, 1024]
        # 여기서는 두 개의 ConvTranspose1d로 각각 길이를 ×2씩 (총 ×4) 업샘플링합니다.
        self.layer_xy = nn.Sequential(
            # [batch, 256, 256] → [batch, 128, 512]
            nn.ConvTranspose1d(256, 128, kernel_size=4, stride=2, padding=1, bias=False),
            nn.ReLU(True),
            # [batch, 128, 512] → [batch, 1, 1024]
            nn.ConvTranspose1d(128, 1, kernel_size=4, stride=2, padding=1, bias=False),
            nn.Tanh()
        )

    def forward(self, x, y):
        # x: [batch, 100, 1], y: [batch, 7, 1]
        x = self.layer_x(x)  # → [batch, 128, 256]
        y = self.layer_y(y)  # → [batch, 128, 256]
        xy = torch.cat([x, y], dim=1)  # 채널 합치기: [batch, 256, 256]
        xy = self.layer_xy(xy)         # → [batch, 1, 1024]
        return xy
class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()

        self.layer_x = nn.Sequential(
            # 입력: [batch, 1, 1024] → [batch, 16, 204]
            nn.Conv1d(1, 16, kernel_size=7, stride=5, padding=1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            # [batch, 16, 204] → [batch, 32, 51]
            nn.Conv1d(16, 32, kernel_size=6, stride=4, padding=1, bias=False),
            nn.LeakyReLU(0.2, inplace=True)
        )

        self.layer_y = nn.Sequential(
            # 입력: [batch, 7, 1024] → [batch, 16, 204]
            nn.Conv1d(7, 16, kernel_size=7, stride=5, padding=1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            # [batch, 16, 204] → [batch, 32, 51]
            nn.Conv1d(16, 32, kernel_size=6, stride=4, padding=1, bias=False),
            nn.LeakyReLU(0.2, inplace=True)
        )

        self.layer_xy = nn.Sequential(
            # Concatenated input: [batch, 64, 51]
            # [batch, 64, 51] → [batch, 128, 25]
            nn.Conv1d(64, 128, kernel_size=4, stride=2, padding=1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            # [batch, 128, 25] → [batch, 128, 12]
            nn.Conv1d(128, 128, kernel_size=4, stride=2, padding=1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            # [batch, 128, 12] → [batch, 1, 1] (커널 사이즈를 12로 지정)
            nn.Conv1d(128, 1, kernel_size=12, stride=1, padding=0, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x, y):
        # x: [batch, 1, 1024], y: [batch, 7, 1024]
        x = self.layer_x(x)  # → [batch, 32, 51]
        y = self.layer_y(y)  # → [batch, 32, 51]
        xy = torch.cat([x, y], dim=1)  # → [batch, 64, 51]
        xy = self.layer_xy(xy)         # → [batch, 1, 1]
        return xy


class Classifier(nn.Module):
    def __init__(self):
        super(Classifier,self).__init__()
        self.features = nn.Sequential(

            # size 1024 -> 256
            nn.Conv2d(1, 64, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            nn.ReLU(),
            nn.MaxPool2d(1, 2),

            # size 256 -> 64
            nn.Conv2d(64,128,(4,1),stride=(2,1),padding=(1,0), bias=False),
            nn.ReLU(),
            nn.MaxPool2d(1,2))


        self.flatten = nn.Sequential(

            nn.Linear(64*128,128),
            nn.ReLU(),

            nn.Linear(128,7))

    def forward(self,x):
        x=self.features(x)
        x=x.view(-1, 64 * 128)
        x=self.flatten(x)

        return x

