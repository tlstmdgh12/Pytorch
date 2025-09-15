import torch
import torch.nn as nn
from torchsummary import summary
"""
SimCLR, Linear_classifier architecture 관련
"""

# SimCLR architecture
class Encoder(nn.Module):
    def __init__(self):
        super(Encoder, self).__init__()

        self.features = nn.Sequential(

            # size 10240->2560
            nn.Conv2d(in_channels=1, out_channels=32, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True),
            # nn.Tanh(),
            # nn.ReLU(True),
            # nn.Dropout(0.3),
            nn.MaxPool2d(1, 2),

            # size 2560->640
            nn.Conv2d(32,64,kernel_size=(4,1),stride=(2,1),padding=(1,0), bias=False),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            # nn.Tanh(),
            # nn.ReLU(True),
            # nn.Dropout(0.3),
            nn.MaxPool2d(1, 2),

            # size 640->160
            nn.Conv2d(64, 128, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            # nn.Tanh(),
            # nn.ReLU(True),
            # nn.Dropout(0.3),
            nn.MaxPool2d(1, 2),

            # size 160 -> (40,1)
            nn.Conv2d(128, 256, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            # nn.Tanh(),
            # nn.ReLU(True),
            # nn.Dropout(0.3),
            nn.MaxPool2d(1, 2))

        # final layer is fully connected
        self.flatten = nn.Sequential(
            nn.Linear(40 * 256, 128))

    def forward(self, x):
         x = self.features(x)
         x = x.view(-1, 40 * 256)
         x = self.flatten(x)

         return x

# MLP(classifier) architecture
class Latent_lincls(nn.Module):
    def __init__(self):
        super(Latent_lincls, self).__init__()

        #trained enc에 lincls 붙여서 latent z를 classify
        self.lincls = nn.Sequential(
            nn.Linear(128,64),
            nn.ReLU(),
            # nn.LeakyReLU(0.2),

            nn.Linear(64,7))
            # nn.Linear(100,7))

    def forward(self, x):
         x = self.lincls(x)
         return x

if __name__ == "__main__":

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    enc = Encoder().to(device)
    summary(enc, input_size=(1,10240,1))  #input size(chnnaels, H, W)