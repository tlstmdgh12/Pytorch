import torch
import torch.nn as nn
import torch.nn.functional as F
from torchsummary import summary
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

class Encoder(nn.Module):
    def __init__(self):
        super(Encoder, self).__init__()

        self.features = nn.Sequential(

            # size (1,28,28) -> (32,13,13)
            nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, stride=1),
            # nn.BatchNorm2d(32),
            # nn.ReLU(),
            nn.LeakyReLU(0.2),
            # nn.Tanh(),
            # nn.Dropout(0.3),
            nn.MaxPool2d(2),

            # size (32,13,13) -> (64,5,5)
            nn.Conv2d(32, 64, 3, 1),
            # nn.BatchNorm2d(64),
            # nn.ReLU(),
            nn.LeakyReLU(0.2),
            # nn.Tanh(),
            # nn.Dropout(0.3),
            nn.MaxPool2d(2))

        self.classifier = nn.Sequential(
            # nn.Linear(64 * 5 * 5, 128))
            nn.Linear(64*5*5,64*5),
            nn.ReLU(),

            nn.Linear(64*5,128))

    def forward(self,x):
        x = self.features(x)
        x = x.view(-1, 64 * 5 * 5)
        x = self.classifier(x)
        # x = F.normalize(x)

        return x
class Encoder_2(nn.Module):
    def __init__(self):
        super(Encoder_2, self).__init__()

        self.features = nn.Sequential(

            # size (1,28,28) -> (32,13,13)
            nn.Conv2d(in_channels=1, out_channels=64, kernel_size=3, stride=1),
            # nn.BatchNorm2d(32),
            nn.ReLU(),
            # nn.LeakyReLU(0.2),
            # nn.Tanh(),
            # nn.Dropout(0.3),
            nn.MaxPool2d(2))

            # # size (32,13,13) -> (64,5,5)
            # nn.Conv2d(32, 64, 3, 1),
            # # nn.BatchNorm2d(64),
            # # nn.ReLU(),
            # # nn.LeakyReLU(0.2),
            # nn.Tanh(),
            # # nn.Dropout(0.3),
            # nn.MaxPool2d(2))

        self.classifier = nn.Sequential(
            nn.Linear(64 * 13 * 13, 512),
            nn.ReLU(),

            nn.Linear(512, 128))

    def forward(self,x):
        x = self.features(x)
        x = x.view(-1, 64 * 13 * 13)
        x = self.classifier(x)
        # x = F.normalize(x)

        return x

class Encoder_3(nn.Module):
    def __init__(self):
        super(Encoder_3, self).__init__()

        self.features = nn.Sequential(

            # size (1,28,28) -> (32,13,13)
            nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, stride=1),
            # nn.BatchNorm2d(32),
            # nn.ReLU(),
            # nn.LeakyReLU(0.2),
            nn.Tanh(),
            # nn.Dropout(0.3),
            nn.MaxPool2d(2),

            # size (32,13,13) -> (64,5,5)
            nn.Conv2d(32, 64, 3, 1),
            # nn.BatchNorm2d(64),
            # nn.ReLU(),
            # nn.LeakyReLU(0.2),
            nn.Tanh(),
            # nn.Dropout(0.3),
            nn.MaxPool2d(2))

        self.classifier = nn.Sequential(
            nn.Linear(64 * 5 * 5, 64))

    def forward(self,x):
        x = self.features(x)
        x = x.view(-1, 64 * 5 * 5)
        x = self.classifier(x)
        # x = F.normalize(x)

        return x

# model = Encoder_2().to(device)
#
# summary(model, (1,28,28))
#



