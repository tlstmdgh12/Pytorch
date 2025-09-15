import torch
import torch.nn as nn
from torchsummary import summary
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


class Encoder(nn.Module):
    def __init__(self):
        super(Encoder, self).__init__()

        self.features = nn.Sequential(

            # size 1020->511
            nn.Conv2d(in_channels=1, out_channels=64, kernel_size=(4, 1), stride=(2, 1), padding=(2, 0), bias=False),
            # nn.BatchNorm2d(64),
            # nn.LeakyReLU(0.2, inplace=True),
            # nn.Tanh(),
            nn.ReLU(True),
            # nn.Dropout(0.5),
            # nn.MaxPool2d(1, 2),

            # size 511->256
            nn.Conv2d(64, 128, kernel_size=(4, 1), stride=(2, 1), padding=(2, 0), bias=False),
            # nn.BatchNorm2d(128),
            # nn.LeakyReLU(0.2, inplace=True),
            # nn.Tanh(),
            nn.ReLU(True),
            # nn.Dropout(0.5),
            # nn.MaxPool2d(1, 2),

            # size 256->128
            nn.Conv2d(128, 256, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            # nn.BatchNorm2d(256),
            # nn.LeakyReLU(0.2, inplace=True),
            nn.ReLU(True),
            # nn.Dropout(0.5),

            # size 128->64
            nn.Conv2d(256, 512, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            # nn.BatchNorm2d(512),
            # nn.LeakyReLU(0.2, inplace=True))
            # nn.Tanh(),
            nn.ReLU(True))
            # nn.Dropout(0.5))
            # nn.MaxPool2d(1, 2))

            # size 64->32
            # nn.Conv2d(256, 512, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            # # nn.BatchNorm2d(256),
            # nn.LeakyReLU(0.2, inplace=True))
            # # nn.Tanh(),
            # # nn.ReLU(True))
            # # nn.Dropout(0.3)

        self.classifier = nn.Sequential(
            nn.Linear(512 * 64, 512 * 4),
            nn.ReLU(),

            nn.Linear(512 * 4, 128))

            # nn.Linear(256 * 64, 100))

    def forward(self, x):
        x = self.features(x)
        x = x.view(-1, 512 * 64)
        x = self.classifier(x)

        return x


class Encoder_2(nn.Module):
    def __init__(self):
        super(Encoder_2, self).__init__()

        self.features = nn.Sequential(

            # size 1020->255
            nn.Conv2d(in_channels=1, out_channels=64, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            # nn.BatchNorm2d(64),
            # nn.LeakyReLU(0.2, inplace=True),
            # nn.Tanh(),
            nn.ReLU(True),
            nn.Dropout(0.5),
            nn.MaxPool2d(1, 2),

            # size 255->64
            nn.Conv2d(64, 128, kernel_size=(4, 1), stride=(2, 1), padding=(2, 0), bias=False),
            # nn.BatchNorm2d(128),
            # nn.LeakyReLU(0.2, inplace=True),
            # nn.Tanh(),
            nn.ReLU(True),
            nn.Dropout(0.5),
            nn.MaxPool2d(1, 2))
            # nn.Dropout(0.5))
            # nn.MaxPool2d(1, 2))

            # size 64->32
            # nn.Conv2d(256, 512, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            # # nn.BatchNorm2d(256),
            # nn.LeakyReLU(0.2, inplace=True))
            # # nn.Tanh(),
            # # nn.ReLU(True))
            # # nn.Dropout(0.3)

        self.classifier = nn.Sequential(
            nn.Linear(128 * 64, 128 * 8),
            nn.ReLU(),

            nn.Linear(128 * 8, 128))

            # nn.Linear(256 * 64, 100))

    def forward(self, x):
        x = self.features(x)
        x = x.view(-1, 128 * 64)
        x = self.classifier(x)

        return x

class Latent_lincls(nn.Module):
    def __init__(self):
        super(Latent_lincls, self).__init__()

        #trained enc에 lincls 붙여서 latent z를 classify
        self.lincls = nn.Sequential(
            nn.Linear(128,32),
            # nn.ReLU(),
            # nn.LeakyReLU(0.2),

            nn.Linear(32,2))

            # nn.Linear(100,7))

    def forward(self, x):
         x = self.lincls(x)
         return x


# enc = Encoder_2().to(device)
# dec = Decoder_2().to(device)
#
# # classifier = Classifier().to(device)
# #
# summary(enc, input_size=(1, 1020, 1)) # size = (channel, signel_len, 너비)
# summary(dec, input_size=(1,128))
# # summary(classifier, input_size=(1, 1020, 1)) # size = (channel, signel_len, 너비)
#
# #





