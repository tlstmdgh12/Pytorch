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


class Latent_lincls(nn.Module):
    def __init__(self):
        super(Latent_lincls, self).__init__()

        #trained enc에 lincls 붙여서 latent z를 classify
        self.lincls = nn.Sequential(
            nn.Linear(32,16),
            nn.ReLU(),
            # nn.LeakyReLU(0.2),

            nn.Linear(16,2))

            # nn.Linear(100,7))

    def forward(self, x):
         x = self.lincls(x)
         return x

# enc = Encoder().to(device)
# dec = Decoder().to(device)

# classifier = Classifier().to(device)

# summary(enc, input_size=(17, 64, 1)) # size = (channel, signel_len, 너비)
# summary(dec, input_size=(1,32))
# summary(classifier, input_size=(17, 64, 1)) # size = (channel, signel_len, 너비)

#


