import classification.model.cnn as Cnn
import sub.Data_load as load
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from matplotlib import pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix
from sklearn.metrics import f1_score
from sklearn.metrics import confusion_matrix
torch.cuda.empty_cache() #gpu 캐시 데이터 삭제 - gpu out-of-memory 해결
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

#각 클래스 갯수 입력(정상 1개, 이상 3개)
Major_x,Major_y,Minor_x,Minor_y = load.Imbal_class_Read('D:/spec_1sec/128/spec_vibration',10,10)

#각 클래스 갯수 입력(정상 1개, 이상 3개) - vibration, acoustic 섞어서
# Major_x,Major_y,Minor_x,Minor_y = load.Each_folder_Read('D:/spec_1sec/128/spec_vibration','D:/spec_1sec/128/spec_acoustic',1000,220)

# major(정상)_train 갯수, 전체 minor(이상)_train 갯수 입력
Train_x,Train_y,Test_x,Test_y = Cnn.Data_split(Major_x,Major_y,Minor_x,Minor_y,8,24)

#data_loader
trainset,testset,train_loader,test_loader = Cnn.Data_loader(Train_x,Train_y,Test_x,Test_y,4,2)

# CNN 구조 불러오기
cnn = Cnn.CNN().to(device)

# 모델 학습, train(train_loader,model,learning_rate,epochs)
Cnn.train(train_loader,cnn,1e-3,50)

#모델 평가, evalutate(model, test_loader)
y,pred_y=Cnn.evalutate(cnn,test_loader)

# 여러 평가지표 확인(패키지 활용)
confusion_matrix = Cnn.get_clf_eval(y,pred_y)
