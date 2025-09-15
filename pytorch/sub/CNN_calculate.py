import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import numpy as np
import os
import pandas as pd
import time
import os.path
import glob
import PIL
from torch.utils.data import DataLoader
from torchvision.utils import make_grid
from matplotlib import pyplot as plt
import random
import math
import gc
from sklearn.preprocessing import MaxAbsScaler
from torchvision import models
from torchsummary import summary
import imageio
import pickle

## cov / convTrans layer 출력값 계산 --------------------------------------------
#ConvTraspose2d output size 계산
def ConvTraspose2d_outsize(input_size, filter_size, stride, input_padding, output_padding):
    output_size = (input_size-1) * stride - (2 * input_padding) + filter_size + output_padding
    return output_size

# Conv2d output size 계산
def Conv2d_outsize(input_size, filter_size, stride, padding):
    output_size = math.trunc(((input_size-filter_size+(2*padding))/stride))+1
    return output_size

def Conv1d_outputsize(input_size, filter_size, stride, padding):
    output_size = math.trunc(((input_size+(2*padding)-1*(filter_size-1)-1)/stride)+1)
    return output_size

def ConvTranspose1d_outputsize(input_size, filter_size, stride, padding, output_padding):
    output_size = math.trunc((input_size-1)*stride-(2*padding)+1*(filter_size-1)+output_padding+1)
    return output_size



a = torch.Tensor(1, 17, 65, 1)
m = nn.ConvTranspose2d(17, 32, kernel_size=(4, 1), stride=(4, 1), padding=(1, 0))
output1=m(a)

m2=nn.Upsample(scale_factor=2)
output2 = m2(output1)

#패딩 0이면 높이의 아웃풋은 항상 1

#(128,128) - (5,5)
# Conv2d_outsize(input_size, filter_size, stride, padding) ---------------------------
# Conv2d_outsize(input_size, filter_size, stride, padding)
one_layer = Conv2d_outsize(224,4,2,1)   # 128 -> 64
two_layer = Conv2d_outsize(511,4,2,2)   # 64->32
three_layer = Conv2d_outsize(255,4,2,2)  # 32 ->10
four_layer = Conv2d_outsize(126,4,2,1)  # 10->4
five_layer = Conv2d_outsize(63,3,2,0)   # 4->1

#max fooling 계산용
a = torch.Tensor(1, 1, one_layer)
pool = nn.MaxPool1d(2)
a = pool(a)



# ConvTraspose2d_outsize(input_size, filter_size, stride, input_padding, output_padding):
one_layer = ConvTraspose2d_outsize(224,8,4,2,1)  # 1 -> 4
a=nn.Upsample(1, 2)
ex = torch.Tensor(64)
ex = a(ex)

two_layer = ConvTraspose2d_outsize(255,8,4,2,0) # 4 -> 14
three_layer = ConvTraspose2d_outsize(256,4,2,2,1) # 14 -> 30
four_layer = ConvTraspose2d_outsize(511,4,2,2,0)  # 30 -> 63
five_layer = ConvTraspose2d_outsize(63,4,2,0) # 63 -> 128



# (256,256) - (5,4) 계산 완료
# Conv2d_outsize(input_size, filter_size, stride, padding) ---------------------------
# one_layer = Conv2d_outsize(256,14,7,1)  # 256 -> 35    이게 좋음
# two_layer = Conv2d_outsize(35,4,2,1)   # 35->17
# three_layer = Conv2d_outsize(17,5,3,1) #17 ->5
# four_layer = Conv2d_outsize(5,4,2,0)   #5->1

## 성능 이 중에서 제일 좋음
# one_layer = ConvTraspose2d_outsize(1,4,1,0,0)  # 1 -> 4
# two_layer = ConvTraspose2d_outsize(4,5,3,0,0) # 4 -> 14
# three_layer = ConvTraspose2d_outsize(14,5,3,2,1) # 14 -> 41
# four_layer = ConvTraspose2d_outsize(41,5,2,0,0)  # 41 -> 85
# five_layer = ConvTraspose2d_outsize(85,6,3,1,0) # 85 -> 256

#CNN 용
# Conv2d_outsize(input_size, filter_size, stride, padding) ---------------------------



#1D CNN------------------------------------------

one_layer = Conv1d_outputsize(10240,8,4,2)   # 10240-> 2560
two_layer = Conv1d_outputsize(2560,8,2,1)    # 852 -> 426
three_layer = Conv1d_outputsize(426,4,2,1)  # 426 -> 213
four_layer = Conv1d_outputsize(213,4,2,1)   # 213 -> 106
five_layer = Conv1d_outputsize(106,106,1,0) # 106 -> 1

one_layer =  ConvTranspose1d_outputsize(1,106,1,0,0)    # 1->106
two_layer = ConvTranspose1d_outputsize(106,5,2,1,0)     # 106->213
three_layer = ConvTranspose1d_outputsize(213,4,2,1,0)   # 213->426
four_layer = ConvTranspose1d_outputsize(426,4,2,1,1)  #426->853
five_layer = ConvTranspose1d_outputsize(853,6,3,1,0)

input1 = torch.randn(32,256,106)
m1=nn.Conv1d(256, 1, 106, 1, 0, bias=False)
output1 = m1(input1)











