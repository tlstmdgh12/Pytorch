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
from PIL import Image
from sklearn.preprocessing import MaxAbsScaler
import imageio
import pickle
import sub.Data_load as load
import GAN.models.DCGAN as dcgan

data = np.array(load.Folder_data_Read('D:/spec_1sec/N_40',10)).reshape(-1,256,256)


# (128,128)csv
def compression(data):
    ex = []

    for i in range(len(data)):
        for j in range(len(data[0])):
            if j % 2 == 0:
                for k in range(len(data[0][0])):
                    if k % 2 == 0:
                        a = (data[i][j][k] + data[i][j][k+1] + data[i][j+1][k] + data[i][j + 1])[k+1] / 4
                        ex.append(a)

    ex = np.array(ex).reshape(-1,int(len(data[0]) / 2), int(len(data[0]) / 2))
    return ex

ex_2=compression(data)
