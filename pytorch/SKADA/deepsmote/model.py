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
class Decoder(nn.Module):
    def __init__(self):
        super(Decoder, self).__init__()

        self.fc = nn.Sequential(
            nn.Linear(128, 512 * 4),
            nn.ReLU(),

            nn.Linear(512 * 4, 512 * 64))

        # deconvolutional filters, essentially inverse of convolutional filters
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(in_channels=512, out_channels=256, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            # nn.BatchNorm2d(32),
            # nn.ReLU(True),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.5),

            nn.ConvTranspose2d(256, 128, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            # nn.BatchNorm2d(64),
            # nn.ReLU(True),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.5),

            nn.ConvTranspose2d(128, 64, kernel_size=(4, 1), stride=(2, 1), padding=(2, 0),output_padding=(1, 0), bias=False),
            # nn.BatchNorm2d(64),
            # nn.ReLU(True),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.5),

            nn.ConvTranspose2d(64, 1, kernel_size=(4, 1), stride=(2, 1), padding=(2, 0), bias=False),
            nn.Tanh())

    def forward(self, x):
        # print('dec')
        # print('input ',x.size())
        x = self.fc(x)
        x = x.view(-1, 512, 64, 1)
        x = self.deconv(x)
        return x

class Encoder_2(nn.Module):
    def __init__(self):
        super(Encoder_2, self).__init__()

        self.features = nn.Sequential(

            # size 897->224
            nn.Conv2d(in_channels=1, out_channels=64, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            # nn.BatchNorm2d(64),
            # nn.LeakyReLU(0.2, inplace=True),
            # nn.Tanh(),
            nn.ReLU(True),
            # nn.Dropout(0.5),
            nn.MaxPool2d(1, 2),

            # size 224->56
            nn.Conv2d(64, 128, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            # nn.BatchNorm2d(128),
            # nn.LeakyReLU(0.2, inplace=True),
            # nn.Tanh(),
            nn.ReLU(True),
            # nn.Dropout(0.5),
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
            nn.Linear(128 * 56, 128 * 4),
            nn.ReLU(),

            nn.Linear(128 * 4, 64))

            # nn.Linear(256 * 64, 100))

    def forward(self, x):
        x = self.features(x)
        x = x.view(-1, 128 * 56)
        x = self.classifier(x)

        return x
class Decoder_2(nn.Module):
    def __init__(self):
        super(Decoder_2, self).__init__()

        self.fc = nn.Sequential(
            nn.Linear(64, 128 * 4),
            nn.ReLU(),

            nn.Linear(128 * 4, 128 * 56))

        # deconvolutional filters, essentially inverse of convolutional filters
        self.deconv = nn.Sequential(

            # 56 -> 224
            nn.ConvTranspose2d(in_channels=128, out_channels=64, kernel_size=(8, 1), stride=(4, 1), padding=(2, 0), bias=False),
            # nn.BatchNorm2d(64),
            # nn.ReLU(True),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.5),

            #224 -> 897
            nn.ConvTranspose2d(64, 1, kernel_size=(8, 1), stride=(4, 1), padding=(2, 0),output_padding=(1, 0), bias=False),
            nn.Tanh())

    def forward(self, x):
        # print('dec')
        # print('input ',x.size())
        x = self.fc(x)
        x = x.view(-1, 128, 56, 1)
        x = self.deconv(x)
        return x

class Classifier(nn.Module):
    def __init__(self):
        super(Classifier,self).__init__()
        self.features = nn.Sequential(

            # size 897 -> 224
            nn.Conv2d(1, 64, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            nn.ReLU(),
            nn.MaxPool2d(1, 2),

            # size 224 -> 56
            nn.Conv2d(64,128,(4,1),stride=(2,1),padding=(2,0), bias=False),
            nn.ReLU(),
            nn.MaxPool2d(1,2))


        self.flatten = nn.Sequential(

            nn.Linear(56*128,2*128),
            nn.ReLU(),

            nn.Linear(2 * 128, 32),
            nn.ReLU(),

            nn.Linear(32,2))

    def forward(self,x):
        x=self.features(x)
        x=x.view(-1, 56 * 128)
        x=self.flatten(x)

        return x

enc = Encoder_2().to(device)
dec = Decoder_2().to(device)

# classifier = Classifier().to(device)
#
summary(enc, input_size=(1, 897, 1)) # size = (channel, signel_len, 너비)
summary(dec, input_size=(1,64))
# summary(classifier, input_size=(1, 1020, 1)) # size = (channel, signel_len, 너비)

#





