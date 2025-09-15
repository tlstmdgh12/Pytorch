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
        nn.init.constant_(m.bias.data, 0)

'## 1D Structure(Batch_size, channel_size, lengh)------------------------------------------------------------------------'


class Generator2(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer_x = nn.Sequential(
            #input 1->128
            nn.ConvTranspose1d(100, 256, 128, 1, 0, bias=False),
            # nn.BatchNorm1d(256),
            nn.ReLU(True),
            # nn.LeakyReLU(0.2),
            # nn.Dropout(0.5),

            # input 128->256
            nn.ConvTranspose1d(256, 128, 4, 2, 1, bias=False),
            # nn.BatchNorm1d(128),
            nn.ReLU(True))
            # nn.LeakyReLU(0.2),
            # nn.Dropout(0.5))

        self.layer_y = nn.Sequential(
            # input 1->128
            nn.ConvTranspose1d(7, 256, 128, 1, 0, bias=False),
            # nn.BatchNorm1d(256),
            nn.ReLU(True),
            # nn.LeakyReLU(0.2),
            # nn.Dropout(0.5),

            # input 128->256
            nn.ConvTranspose1d(256, 128, 4, 2, 1, bias=False),
            # nn.BatchNorm1d(128),
            nn.ReLU(True),)
            # nn.LeakyReLU(0.2),
            # nn.Dropout(0.5))

        self.layer_xy = nn.Sequential(

            # input 256->512
            nn.ConvTranspose1d(256, 128, 4, 2, 1, bias=False),
            # nn.BatchNorm1d(128),
            nn.ReLU(True),
            # nn.LeakyReLU(0.2),
            # nn.Dropout(0.5),

            # input 512->2048
            nn.ConvTranspose1d(128, 64, 6, 4, 1,0, bias=False),
            # nn.BatchNorm1d(64),
            nn.ReLU(True),
            # nn.LeakyReLU(0.2),
            # nn.Dropout(0.5),

            # input 2048->10240
            nn.ConvTranspose1d(64, 1, 7, 5, 1,0, bias=False),
            nn.Tanh())

    def forward(self, x, y):
        x = self.layer_x(x)
        y = self.layer_y(y)

        # concat x and y
        xy = torch.cat([x, y], dim=1)
        xy = self.layer_xy(xy)
        return xy
class Discriminator2(nn.Module):
    def __init__(self):
        super().__init__()

        self.layer_x = nn.Sequential(
            # size 10240 -> 2048
            nn.Conv1d(1, 16, kernel_size=7, stride=5, padding=1, bias=False),
            # nn.BatchNorm1d(16),
            nn.LeakyReLU(0.2, inplace=True),
            # nn.Dropout(0.5),

            # size 2048 -> 512
            nn.Conv1d(16, 32, kernel_size=6, stride=4, padding=1, bias=False),
            # nn.BatchNorm1d(32),
            nn.LeakyReLU(0.2, inplace=True))
            # nn.Dropout(0.5),)

        self.layer_y = nn.Sequential(
            # size 10240 -> 2048
            nn.Conv1d(7, 16, kernel_size=7, stride=5, padding=1, bias=False),
            # nn.BatchNorm1d(16),
            nn.LeakyReLU(0.2, inplace=True),
            # nn.Dropout(0.5),

            # size 2048 -> 512
            nn.Conv1d(16, 32, kernel_size=6, stride=4, padding=1, bias=False),
            # nn.BatchNorm1d(32),
            nn.LeakyReLU(0.2, inplace=True))
            # nn.Dropout(0.5),)

        self.layer_xy = nn.Sequential(

            # size 512 -> 256
            nn.Conv1d(64, 128, kernel_size=4, stride=2, padding=1, bias=False),
            # nn.BatchNorm1d(128),
            nn.LeakyReLU(0.2, inplace=True),
            # nn.Dropout(0.5),

            # size 256 -> 128
            nn.Conv1d(128, 128, kernel_size=4,stride=2, padding=1, bias=False),
            # nn.BatchNorm1d(128),
            nn.LeakyReLU(0.2, inplace=True),
            # nn.Dropout(0.5),

            # size 128-> 1
            nn.Conv1d(128, 1, kernel_size=128, stride=1, padding=0, bias=False),
            nn.Sigmoid())

    def forward(self, x, y):
        x = self.layer_x(x)
        y = self.layer_y(y)

        # concat image layer and label layer output
        xy = torch.cat([x, y], dim=1)
        xy = self.layer_xy(xy)
        return xy


class Classifier(nn.Module):
    def __init__(self):
        super(Classifier,self).__init__()
        self.features = nn.Sequential(

            # size 10240 -> 2560
            nn.Conv2d(1, 32, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            nn.ReLU(),
            nn.MaxPool2d(1, 2),

            # size 2560 -> 640
            nn.Conv2d(32,64,(4,1),stride=(2,1),padding=(1,0), bias=False),
            nn.ReLU(),
            nn.MaxPool2d(1,2),

            # size 640 -> 160
            nn.Conv2d(64, 128, (4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            nn.ReLU(),
            nn.MaxPool2d(1, 2),

            # size 160 -> 40
            nn.Conv2d(128, 256,(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            nn.ReLU(),
            nn.MaxPool2d(1, 2))

        self.flatten = nn.Sequential(
            # nn.Dropout(0.5),

            nn.Linear(40*256,128),
            nn.ReLU(),
            # nn.Dropout(0.5),

            nn.Linear(128,64),
            nn.ReLU(),

            nn.Linear(64,7))

    def forward(self,x):
        x=self.features(x)
        x=x.view(-1,40*256)
        x=self.flatten(x)

        return x
