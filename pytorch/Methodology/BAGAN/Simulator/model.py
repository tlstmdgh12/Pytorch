import torch.nn as nn
import torch
from torchsummary import summary

class Encoder(nn.Module):
    def __init__(self):
        super(Encoder, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, (4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.3),
            nn.MaxPool2d(1, 2),

            nn.Conv2d(16, 32, (4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.3),
            nn.MaxPool2d(1, 2),

            nn.Conv2d(32, 64, (4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.3),
            nn.MaxPool2d(1, 2),

            nn.Conv2d(64, 128, (4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.3),
            nn.MaxPool2d(1, 2),
        )

        self.fc_mu = nn.Linear(40 * 128, 128)
        self.fc_logvar = nn.Linear(40 * 128, 128)

    def forward(self, x):
        x = self.features(x)
        x = x.view(-1, 40 * 128)
        mu = self.fc_mu(x)
        logvar = self.fc_logvar(x)
        return mu, logvar
class Decoder(nn.Module):
    def __init__(self, latent_dim=128):
        super(Decoder, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(latent_dim, 128 * 40 * 1),
            nn.ReLU()
        )

        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(128, 64, (8, 1), stride=(4, 1), padding=(2, 0), bias=False),
            nn.ReLU(True),
            nn.Dropout(0.3),

            nn.ConvTranspose2d(64, 32, (8, 1), stride=(4, 1), padding=(2, 0), bias=False),
            nn.ReLU(True),
            nn.Dropout(0.3),

            nn.ConvTranspose2d(32, 16, (8, 1), stride=(4, 1), padding=(2, 0), bias=False),
            nn.ReLU(True),
            nn.Dropout(0.3),

            nn.ConvTranspose2d(16, 1, (8, 1), stride=(4, 1), padding=(2, 0), bias=False),
            nn.Tanh()
        )

    def forward(self, x):
        x = self.fc(x)
        x = x.view(-1, 128, 40, 1)
        x = self.deconv(x)
        return x

class Generator(nn.Module):
    def __init__(self, latent_dim=128):
        super(Generator, self).__init__()
        self.model = Decoder(latent_dim)  # VAE의 Decoder를 그대로 사용

    def forward(self, x):
        return self.model(x)
class Discriminator(nn.Module):
    def __init__(self, encoder, num_classes=7):
        """
        Encoder의 구조를 그대로 가져와서 Discriminator를 생성
        """
        super(Discriminator, self).__init__()

        # 🔹 Encoder의 합성곱 계층을 그대로 사용
        self.features = encoder.features  # CNN 기반 특징 추출 레이어 공유

        # 🔹 Fully Connected Layer (판별을 위한 FC 레이어 추가)
        self.fc = nn.Sequential(
            nn.Linear(40 * 128, 128),  # Encoder 출력 크기를 그대로 사용
            nn.LeakyReLU(0.2),
            nn.Linear(128, num_classes + 1),  # Fake Class 포함
            nn.Softmax(dim=1)  # 확률 분포 반환
        )

    def forward(self, x):
        x = self.features(x)  # 🔹 CNN을 통해 특징 추출
        x = x.view(x.size(0), -1)  # 🔹 Flatten (배치 크기, 40*128)
        x = self.fc(x)  # 🔹 FC 레이어 통과
        return x

class Classifier(nn.Module):
    def __init__(self):
        super(Classifier,self).__init__()
        self.features = nn.Sequential(

            # size 10240 -> 2560
            nn.Conv2d(1, 32, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            nn.ReLU(),
            nn.MaxPool2d(1, 2),

            # size 2560 -> 640
            nn.Conv2d(32,64,(4,1),stride=(2,1),padding=(1,0), bias=False),
            nn.ReLU(),
            nn.MaxPool2d(1,2),

            # size 640 -> 160
            nn.Conv2d(64, 128, (4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            nn.ReLU(),
            nn.MaxPool2d(1, 2),

            # size 160 -> 40
            nn.Conv2d(128, 256,(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            nn.ReLU(),
            nn.MaxPool2d(1, 2))

        self.flatten = nn.Sequential(
            # nn.Dropout(0.5),

            nn.Linear(40*256,128),
            nn.ReLU(),
            # nn.Dropout(0.5),

            nn.Linear(128,64),
            nn.ReLU(),

            nn.Linear(64,7))

    def forward(self,x):
        x=self.features(x)
        x=x.view(-1,40*256)
        x=self.flatten(x)

        return x
