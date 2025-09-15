import torch.nn as nn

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
