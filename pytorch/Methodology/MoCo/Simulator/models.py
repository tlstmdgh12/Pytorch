import torch
import torch.nn as nn
from torch.utils.data import TensorDataset
import numpy as np
from sklearn.neighbors import NearestNeighbors
from torchsummary import summary

"""
Model architecture
"""

# MoCo architecture
class Encoder(nn.Module):
    def __init__(self):
        super(Encoder, self).__init__()

        self.features = nn.Sequential(

            # size 10240->2560
            nn.Conv2d(in_channels=1, out_channels=64, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            # nn.BatchNorm2d(64),
            # nn.LeakyReLU(0.2, inplace=True),
            # nn.Tanh(),
            nn.ReLU(True),
            # nn.Dropout(0.3),
            nn.MaxPool2d(1, 2),

            #size 2560->640
            nn.Conv2d(64,128,kernel_size=(4,1),stride=(2,1),padding=(1,0), bias=False),
            # nn.BatchNorm2d(128),
            # nn.LeakyReLU(0.2, inplace=True),
            # nn.Tanh(),
            nn.ReLU(True),
            # nn.Dropout(0.3),
            nn.MaxPool2d(1, 2),

            #size 640->160
            nn.Conv2d(128, 256, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            # nn.BatchNorm2d(256),
            # nn.LeakyReLU(0.2, inplace=True),
            # nn.Tanh(),
            nn.ReLU(True),
            # nn.Dropout(0.3),
            nn.MaxPool2d(1, 2),

            # size 160 -> (40,1)
            nn.Conv2d(256, 512, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            # nn.BatchNorm2d(512),
            # nn.LeakyReLU(0.2, inplace=True),
            # nn.Tanh(),
            nn.ReLU(True),
            # nn.Dropout(0.3),
            nn.MaxPool2d(1, 2))

        # final layer is fully connected
        self.flatten = nn.Sequential(
            nn.Linear(40 * 512, 100))

    def forward(self, x):
         x = self.features(x)
         x = x.view(-1, 40 * 512)
         x = self.flatten(x)

         return x


'# Deepsmote의 decoder 용'
class Decoder(nn.Module):
    def __init__(self):
        super(Decoder, self).__init__()

        self.fc = nn.Sequential(
            nn.Linear(100, 512 * 40 * 1),
            nn.ReLU())

        # deconvolutional filters, essentially inverse of convolutional filters
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(in_channels=512, out_channels=256, kernel_size=(8, 1), stride=(4, 1), padding=(2, 0), bias=False),
            # nn.BatchNorm2d(128),
            nn.ReLU(True),
            # nn.LeakyReLU(0.2, inplace=True),
            # nn.Dropout(0.3),

            nn.ConvTranspose2d(256, 128, kernel_size=(8, 1), stride=(4, 1), padding=(2, 0), bias=False),
            # nn.BatchNorm2d(64),
            nn.ReLU(True),
            # nn.LeakyReLU(0.2, inplace=True),
            # nn.Dropout(0.3),

            nn.ConvTranspose2d(128, 64, kernel_size=(8, 1), stride=(4, 1), padding=(2, 0), bias=False),
            # nn.BatchNorm2d(32),
            nn.ReLU(True),
            # nn.LeakyReLU(0.2, inplace=True),
            # nn.Dropout(0.3),

            nn.ConvTranspose2d(64, 1, kernel_size=(8, 1), stride=(4, 1), padding=(2, 0), bias=False),
            # nn.Sigmoid())
            nn.Tanh())

    def forward(self, x):
        # print('dec')
        # print('input ',x.size())
        x = self.fc(x)
        x = x.view(-1, 512, 40, 1)
        x = self.deconv(x)
        return x

# MLP(classifier) architecture
class Latent_lincls(nn.Module):
    def __init__(self):
        super(Latent_lincls, self).__init__()

        #trained enc에 lincls 붙여서 latent z를 classify
        self.lincls = nn.Sequential(
            nn.Linear(100,64),
            nn.ReLU(),
            # nn.LeakyReLU(0.2),

            nn.Linear(64,7))
            # nn.Linear(100,7))

    def forward(self, x):
         x = self.lincls(x)
         return x

class Mnist_Latent_lincls(nn.Module):
    def __init__(self):
        super(Mnist_Latent_lincls, self).__init__()

        #trained enc에 lincls 붙여서 latent z를 classify
        self.lincls = nn.Sequential(
            nn.Linear(128,64),
            nn.ReLU(),

            nn.Linear(64, 32),
            nn.ReLU(),

            nn.Linear(32,10))

    def forward(self, x):
         x = self.lincls(x)
         return x

    class Mnist_Latent_lincls(nn.Module):
        def __init__(self):
            super(Mnist_Latent_lincls, self).__init__()

            # trained enc에 lincls 붙여서 latent z를 classify
            self.lincls = nn.Sequential(
                nn.Linear(128, 64),
                nn.ReLU(),

                nn.Linear(64, 32),
                nn.ReLU(),

                nn.Linear(32, 10))

        def forward(self, x):
            x = self.lincls(x)
            return x
class Mnist_Latent_lincls_2(nn.Module):
    def __init__(self):
        super(Mnist_Latent_lincls_2, self).__init__()

        #trained enc에 lincls 붙여서 latent z를 classify
        self.lincls = nn.Sequential(

            nn.Linear(64, 32),
            nn.ReLU(),

            nn.Linear(32,10))

    def forward(self, x):
         x = self.lincls(x)
         return x





# class Mnist_Latent_lincls(nn.Module):
#     def __init__(self):
#         super(Mnist_Latent_lincls, self).__init__()
#
#         #trained enc에 lincls 붙여서 latent z를 classify
#         self.lincls = nn.Sequential(
#             nn.Linear(128,64),
#             nn.ReLU(),
#
#             # nn.LeakyReLU(0.2),
#             nn.Linear(64, 32),
#             nn.ReLU(),
#
#             nn.Linear(32,10))
#
#     def forward(self, x):
#          x = self.lincls(x)
#          return x

# enc = Encoder().to(device)
# summary(enc, (1,10240,1))

# Enc = Encoder_v2().to(device)
# Enc = Encoder().to(device)
#
# for name, param in Enc.named_parameters():
#     print(name)