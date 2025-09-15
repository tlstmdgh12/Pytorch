import torch
import torch.nn as nn


# MoCo architecture
class Encoder(nn.Module):
    def __init__(self):
        super(Encoder, self).__init__()

        self.features = nn.Sequential(

            # size 1024->256
            nn.Conv2d(in_channels=1, out_channels=64, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            # nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2),
            # nn.Tanh(),
            # nn.ReLU(True),
            # nn.Dropout(0.3),
            nn.MaxPool2d(1, 2),

            # size 256->64
            nn.Conv2d(64,128,kernel_size=(4,1),stride=(2,1),padding=(1,0), bias=False),
            # nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2),
            # nn.Tanh(),
            # nn.ReLU(True),
            # nn.Dropout(0.3),
            nn.MaxPool2d(1, 2))



        # final layer is fully connected
        self.classifier = nn.Sequential(
            nn.Linear(64 * 128, 8 * 128),
            nn.ReLU(),

            nn.Linear(8 * 128, 100))


    def forward(self, x):
         x = self.features(x)
         x = x.view(-1, 64 * 128)
         x = self.classifier(x)

         return x

# MLP(classifier) architecture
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
