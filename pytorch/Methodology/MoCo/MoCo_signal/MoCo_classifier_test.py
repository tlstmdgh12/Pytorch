import torch
import warnings
import MoCo.models as model
import MoCo.main_moco as moco
import time
import os
import copy
import warnings
import model.structure.CNN as Cnn
import model.structure.DeepSMOTE as Deep
import numpy as np
import math
import pandas as pd
from torch.utils.data import Dataset,DataLoader
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix,f1_score,roc_auc_score
from sklearn import svm, datasets

torch.cuda.empty_cache() #gpu 캐시 데이터 삭제 - gpu out-of-memory 해결
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

Enc = model.Encoder().to(device)

'#1 Load data'
Tr_x, Tr_y, Te_x, Te_y = moco.Data_load(100, 100, 100)

'#2 Train data에 대해서 loader 구축'
total_tr_x = np.concatenate([Tr_x[0], Tr_x[1], Tr_x[2]])
total_tr_x = total_tr_x.reshape(total_tr_x.shape[0], 1, -1, 1)

with torch.no_grad():
    x = torch.Tensor(total_tr_x)
    x = x.to(device)
    tr_z = Enc(x)
    Sum_tr_z = tr_z.detach().cpu().numpy()

Sum_tr_y = np.concatenate((Tr_y[0],Tr_y[1],Tr_y[2]))

'#3 Test data에 대해서 loader 구축'
Te_x = Te_x.reshape(Te_x.shape[0], 1, -1, 1)

with torch.no_grad():
    Te_x = torch.Tensor(Te_x)
    Te_x = Te_x.to(device)
    Te_z = Enc(Te_x)
    Te_z = Te_z.detach().cpu().numpy()

SVM = svm.SVC(kernel='rbf').fit(Sum_tr_z, Sum_tr_y)

Pred_Y = SVM.predict(Te_z)

confusion = confusion_matrix(Te_y, Pred_Y)
accuracy = accuracy_score(Te_y, Pred_Y)

precision_ma = precision_score(Te_y, Pred_Y, average='macro')
recall_ma = recall_score(Te_y, Pred_Y, average='macro')
f1_ma = f1_score(Te_y, Pred_Y, average='macro')

precision_ma = round(precision_ma, 2)
recall_ma = round(recall_ma, 2)
f1_ma = round(f1_ma, 2)












































