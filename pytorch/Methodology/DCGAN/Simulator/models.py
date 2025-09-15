import torch.nn as nn
import torch
from torchsummary import summary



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


# 10240 - 최종적으로 실험결과에 쓰인 모델
class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.main = nn.Sequential(

            #input 1->128
            nn.ConvTranspose1d(in_channels=128, out_channels=128, kernel_size=128, stride=1, padding=0, bias=False),
            # nn.BatchNorm1d(128),
            # nn.ReLU(True),
            nn.LeakyReLU(0.2),
            # nn.Dropout(0.5),

            # input 128->256
            nn.ConvTranspose1d(128, 64, 4, 2, 1, bias=False),
            # nn.BatchNorm1d(64),
            # nn.ReLU(True),
            nn.LeakyReLU(0.2),
            # nn.Dropout(0.5),

            # input 256->512
            nn.ConvTranspose1d(64, 32, 4, 2, 1, bias=False),
            # nn.BatchNorm1d(32),
            # nn.ReLU(True),
            nn.LeakyReLU(0.2),
            # nn.Dropout(0.5),

            # input 512->2048
            nn.ConvTranspose1d(32, 16, 6, 4, 1,0, bias=False),
            # nn.BatchNorm1d(16),
            # nn.ReLU(True),
            nn.LeakyReLU(0.2),
            # nn.Dropout(0.5),

            # input 2048->10240
            nn.ConvTranspose1d(16, 1, 7, 5, 1,0, bias=False),
            nn.Tanh())

    def forward(self, x):
        x = self.main(x)
        return x

class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.main = nn.Sequential(

            # size 10240 -> 2048
            nn.Conv1d(in_channels=1, out_channels=16, kernel_size=7, stride=5, padding=1, bias=False),
            # nn.BatchNorm1d(16),
            nn.LeakyReLU(0.2, inplace=True),
            # nn.Dropout(0.5),

            # size 2048 -> 512
            nn.Conv1d(16, 32, kernel_size=6, stride=4, padding=1, bias=False),
            # nn.BatchNorm1d(32),
            nn.LeakyReLU(0.2, inplace=True),
            # nn.Dropout(0.5),

            # size 512 -> 256
            nn.Conv1d(32, 64, kernel_size=4, stride=2, padding=1, bias=False),
            # nn.BatchNorm1d(64),
            nn.LeakyReLU(0.2, inplace=True),
            # nn.Dropout(0.5),

            # size 256 -> 128
            nn.Conv1d(64, 128, kernel_size=4,stride=2, padding=1, bias=False),
            # nn.BatchNorm1d(128),
            nn.LeakyReLU(0.2, inplace=True),
            # nn.Dropout(0.5),

            # size 128-> 1
            nn.Conv1d(128, 1, kernel_size=128, stride=1, padding=0, bias=False),
            nn.Sigmoid())

    def forward(self, x, y=None):
        x = self.main(x)
        return x

