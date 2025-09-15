from torch import nn


class Discriminator(nn.Module):
    def __init__(self):
        super(Discriminator, self).__init__()

        self.features = nn.Sequential(

            # size 1024->256
            nn.Conv2d(in_channels=1, out_channels=32, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2),
            # nn.ReLU(True),
            nn.MaxPool2d(1, 2),

            # size 256->64
            nn.Conv2d(32,64,kernel_size=(4,1),stride=(2,1),padding=(1,0), bias=False),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2),
            # nn.ReLU(True),
            nn.MaxPool2d(1, 2),

            # size 64->16
            nn.Conv2d(64, 128, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            # nn.Tanh(),
            # nn.ReLU(True),
            # nn.Dropout(0.3),
            nn.MaxPool2d(1, 2))

        # final layer is fully connected
        self.classifier = nn.Sequential(
            nn.Linear(16 * 128, 128))

    def forward(self, x):
         x = self.features(x)
         x = x.view(-1, 16 * 128)
         x = self.classifier(x)

         return x

class Generator(nn.Module):
    def __init__(self):
        super(Generator, self).__init__()

        self.fc = nn.Sequential(
            nn.Linear(128, 16 * 128))

        # deconvolutional filters, essentially inverse of convolutional filters
        self.deconv = nn.Sequential(

            # size 16->64
            nn.ConvTranspose2d(in_channels=128, out_channels=64, kernel_size=(8, 1), stride=(4, 1), padding=(2, 0),bias=False),
            # nn.BatchNorm2d(64),
            nn.ReLU(True),
            # nn.Dropout(0.3),

            #size 64->256
            nn.ConvTranspose2d(in_channels=64, out_channels=32, kernel_size=(8, 1), stride=(4, 1), padding=(2, 0), bias=False),
            # nn.BatchNorm2d(64),
            nn.ReLU(),
            # nn.LeakyReLU(0.2, inplace=True),
            # nn.Dropout(0.3),

            #size 256->1024
            nn.ConvTranspose2d(32, 1, kernel_size=(8, 1), stride=(4, 1), padding=(2, 0), bias=False),
            # nn.BatchNorm2d(128),
            nn.Tanh())

    def forward(self, x):
        # print('dec')
        # print('input ',x.size())
        x = self.fc(x)
        x = x.view(-1, 128, 16, 1)
        x = self.deconv(x)
        return x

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