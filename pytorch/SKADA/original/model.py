import torch
import torch.nn as nn
from torchsummary import summary
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


class Classifier(nn.Module):
    def __init__(self):
        super(Classifier,self).__init__()
        self.features = nn.Sequential(

            # size 1020 -> 255
            nn.Conv2d(1, 64, kernel_size=(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            nn.ReLU(),
            nn.MaxPool2d(1, 2),

            # size 255 -> 64
            nn.Conv2d(64,128,(4,1),stride=(2,1),padding=(2,0), bias=False),
            nn.ReLU(),
            nn.MaxPool2d(1,2))


        self.flatten = nn.Sequential(

            nn.Linear(64*128,2*128),
            nn.ReLU(),

            nn.Linear(2*128,16),
            nn.ReLU(),

            nn.Linear(16,2))

    def forward(self,x):
        x=self.features(x)
        x=x.view(-1, 64 * 128)
        x=self.flatten(x)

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





