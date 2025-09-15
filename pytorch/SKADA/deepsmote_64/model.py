import torch
import torch.nn as nn
from torchsummary import summary
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


class Encoder(nn.Module):
    def __init__(self):
        super(Encoder, self).__init__()

        self.features = nn.Sequential(

            # size 64->32
            nn.Conv2d(in_channels=17, out_channels=32, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            # nn.BatchNorm2d(32),
            # nn.LeakyReLU(0.2, inplace=True),
            # nn.Tanh(),
            nn.ReLU(True),
            nn.Dropout(0.5),
            # nn.MaxPool2d(1, 2),

            #size 32->16
            nn.Conv2d(32,64,kernel_size=(4,1),stride=(2,1),padding=(1,0), bias=False),
            # nn.BatchNorm2d(64),
            # nn.LeakyReLU(0.2, inplace=True),
            # nn.Tanh(),
            nn.ReLU(True),
            nn.Dropout(0.5),

            # size 16->8
            nn.Conv2d(64, 128, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            # nn.BatchNorm2d(64),
            # nn.LeakyReLU(0.2, inplace=True))
            nn.Tanh())
            # nn.ReLU(True))


        # final layer is fully connected
        self.flatten = nn.Sequential(
            nn.Linear(128 * 8, 32))    #size(channel, sig_len)

    def forward(self, x):
         x = self.features(x)
         x = x.view(-1, 128 * 8)
         x = self.flatten(x)

         return x
class Decoder(nn.Module):
    def __init__(self):
        super(Decoder, self).__init__()

        self.fc = nn.Sequential(
            nn.Linear(32, 128 * 8 * 1),
            nn.ReLU())

        # deconvolutional filters, essentially inverse of convolutional filters
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(in_channels=128, out_channels=64, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            # nn.BatchNorm2d(32),
            # nn.ReLU(True),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.5),

            nn.ConvTranspose2d(64, 32, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            # nn.BatchNorm2d(64),
            # nn.ReLU(True),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.5),


            nn.ConvTranspose2d(32, 17, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            nn.Tanh())

    def forward(self, x):
        # print('dec')
        # print('input ',x.size())
        x = self.fc(x)
        x = x.view(-1, 128, 8, 1)
        x = self.deconv(x)
        return x

class Encoder_2(nn.Module):
    def __init__(self):
        super(Encoder_2, self).__init__()

        self.features = nn.Sequential(

            # size 64->32
            nn.Conv2d(in_channels=17, out_channels=32, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True),
            # nn.Tanh(),
            # nn.ReLU(True),
            nn.Dropout(0.5),
            # nn.MaxPool2d(1, 2),

            #size 32->16
            nn.Conv2d(32,64,kernel_size=(4,1),stride=(2,1),padding=(1,0), bias=False),
            # nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True))
            # nn.Tanh())
            # nn.ReLU(True))
            # nn.Dropout(0.5),



        # final layer is fully connected
        self.flatten = nn.Sequential(
            nn.Linear(64 * 16, 32))    #size(channel, sig_len)

    def forward(self, x):
         x = self.features(x)
         x = x.view(-1, 64 * 16)
         x = self.flatten(x)

         return x
class Decoder_2(nn.Module):
    def __init__(self):
        super(Decoder_2, self).__init__()

        self.fc = nn.Sequential(
            nn.Linear(32, 64 * 16 * 1),
            nn.ReLU())

        # deconvolutional filters, essentially inverse of convolutional filters
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(in_channels=64, out_channels=32, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(True),
            # nn.LeakyReLU(0.2, inplace=True),
            # nn.Dropout(0.3),


            nn.ConvTranspose2d(32, 17, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            nn.Tanh())

    def forward(self, x):
        # print('dec')
        # print('input ',x.size())
        x = self.fc(x)
        x = x.view(-1, 64, 16, 1)
        x = self.deconv(x)
        return x

class Classifier(nn.Module):
    def __init__(self):
        super(Classifier,self).__init__()
        self.features = nn.Sequential(

            # size 64->32
            nn.Conv2d(in_channels=17, out_channels=32, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            # nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True),
            # nn.Tanh(),
            # nn.ReLU(True),
            # nn.Dropout(0.3),
            # nn.MaxPool2d(1, 2),

            # size 32->16
            nn.Conv2d(32, 64, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            # nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True))
            # nn.Tanh(),
            # nn.ReLU(True))
            # nn.Dropout(0.3))

            # size 16->8
            # nn.Conv2d(64, 128, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            # # nn.BatchNorm2d(64),
            # # nn.LeakyReLU(0.2, inplace=True))
            # # nn.Tanh())
            # nn.ReLU(True))

        self.flatten = nn.Sequential(
            # nn.Dropout(0.5),

            nn.Linear(64*16,256),
            nn.ReLU(),
            # nn.Dropout(0.5),

            nn.Linear(256,64),
            nn.ReLU(),

            nn.Linear(64,2))

    def forward(self,x):
        x=self.features(x)
        x=x.view(-1,64*16)
        x=self.flatten(x)

        return x
class Classifier_2(nn.Module):
    def __init__(self):
        super(Classifier, self).__init__()
        self.features = nn.Sequential(

            # size 10240 -> 2560
            nn.Conv2d(1, 32, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            nn.ReLU(),

            # size 2560 -> 640
            nn.Conv2d(32, 64, (4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            nn.ReLU(),

            # size 640 -> 160
            nn.Conv2d(64, 128, (4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            nn.ReLU(),
            nn.MaxPool2d(1, 2),

            # size 160 -> 40
            nn.Conv2d(128, 256, (4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            nn.ReLU(),
            nn.MaxPool2d(1, 2))

        self.flatten = nn.Sequential(
            # nn.Dropout(0.5),

            nn.Linear(40 * 256, 128),
            nn.ReLU(),
            # nn.Dropout(0.5),

            nn.Linear(128, 64),
            nn.ReLU(),

            nn.Linear(64, 7))

    def forward(self, x):
        x = self.features(x)
        x = x.view(-1, 40 * 256)
        x = self.flatten(x)

        return x

# enc = Encoder().to(device)
# dec = Decoder().to(device)

classifier = Classifier().to(device)

# summary(enc, input_size=(17, 64, 1)) # size = (channel, signel_len, 너비)
# summary(dec, input_size=(1,32))
# summary(classifier, input_size=(17, 64, 1)) # size = (channel, signel_len, 너비)

#


