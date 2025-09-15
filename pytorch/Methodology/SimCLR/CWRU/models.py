import torch.nn as nn

"""
SimCLR, Linear_classifier architecture 관련
"""

class Encoder(nn.Module):
    def __init__(self):
        super(Encoder, self).__init__()

        self.features = nn.Sequential(

            # size 1024->512
            nn.Conv2d(in_channels=1, out_channels=64, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            nn.BatchNorm2d(64),
            # nn.LeakyReLU(0.2, inplace=True),
            # nn.Tanh(),
            nn.ReLU(True),
            # nn.Dropout(0.5),
            # nn.MaxPool2d(1, 2),

            # size 512->256
            nn.Conv2d(64, 128, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            nn.BatchNorm2d(128),
            # nn.LeakyReLU(0.2, inplace=True),
            # nn.Tanh(),
            nn.ReLU(True),
            # nn.Dropout(0.5),
            # nn.MaxPool2d(1, 2),

            # size 256->128
            nn.Conv2d(128, 256, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            nn.BatchNorm2d(256),
            # nn.LeakyReLU(0.2, inplace=True),
            nn.ReLU(True),
            # nn.Dropout(0.5),

            # size 128->64
            nn.Conv2d(256, 512, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            nn.BatchNorm2d(512),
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

            nn.Linear(512 * 4, 100))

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

            # size 1024->512
            nn.Conv2d(in_channels=1, out_channels=32, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            # nn.BatchNorm2d(64),
            # nn.LeakyReLU(0.2, inplace=True),
            # nn.Tanh(),
            nn.ReLU(True),
            # nn.Dropout(0.5),
            # nn.MaxPool2d(1, 2),

            # size 512->256
            nn.Conv2d(32, 64, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            # nn.BatchNorm2d(64),
            # nn.LeakyReLU(0.2, inplace=True),
            # nn.Tanh(),
            nn.ReLU(True),
            # nn.Dropout(0.5),
            # nn.MaxPool2d(1, 2),

            # size 256->128
            nn.Conv2d(64, 128, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            # nn.BatchNorm2d(128),
            # nn.LeakyReLU(0.2, inplace=True),
            nn.ReLU(True),
            # nn.Dropout(0.5),

            # size 128->64
            nn.Conv2d(128, 256, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            # nn.BatchNorm2d(256),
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
            nn.Linear(256 * 64, 256 * 4),
            nn.ReLU(),

            nn.Linear(256 * 4, 100))

        # nn.Linear(256 * 64, 100))

    def forward(self, x):
        x = self.features(x)
        x = x.view(-1, 256 * 64)
        x = self.classifier(x)

        return x

class Encoder_3(nn.Module):
    def __init__(self):
        super(Encoder_3, self).__init__()

        self.features = nn.Sequential(

            # size 1024->256
            nn.Conv2d(in_channels=1, out_channels=64, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            # nn.BatchNorm2d(64),
            # nn.LeakyReLU(0.2, inplace=True),
            # nn.Tanh(),
            nn.ReLU(True),
            # nn.Dropout(0.5),
            nn.MaxPool2d(1, 2),

            # size 256->64
            nn.Conv2d(64, 128, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            # nn.BatchNorm2d(64),
            # nn.LeakyReLU(0.2, inplace=True),
            # nn.Tanh(),
            nn.ReLU(True),
            # nn.Dropout(0.5),
            nn.MaxPool2d(1, 2))

            # size 64->16
            # nn.Conv2d(128, 256, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            # # nn.BatchNorm2d(128),
            # nn.LeakyReLU(0.2, inplace=True),
            # # nn.ReLU(True),
            # # nn.Dropout(0.5),
            # nn.MaxPool2d(1, 2))


        self.classifier = nn.Sequential(
            nn.Linear(64 * 128, 8 * 128),
            nn.ReLU(),

            nn.Linear(8 * 128, 100))
            # nn.Linear(256 * 64, 100))

    def forward(self, x):
        x = self.features(x)
        x = x.view(-1, 64 * 128)
        x = self.classifier(x)

        return x

class Latent_lincls(nn.Module):
    def __init__(self):
        super(Latent_lincls, self).__init__()

        #trained enc에 lincls 붙여서 latent z를 classify
        self.lincls = nn.Sequential(
            nn.Linear(100,64),
            # nn.ReLU(),
            # nn.LeakyReLU(0.2),

            nn.Linear(64,7))

            # nn.Linear(100,7))

    def forward(self, x):
         x = self.lincls(x)
         return x