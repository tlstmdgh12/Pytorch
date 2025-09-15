import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import Dataset,DataLoader,random_split
from torchvision.transforms import ToTensor, ToPILImage


"""
클래스의 인덱스로 접근하는 방법

 __init__ : 객체가 생성될 때 한번만 실행되는 메소드
__getiem__ : 객체의 인덱스를 접근하여 슬라이싱을 가능하도록 하는 메소드
__len__ : 데이터셋의 전체 길이를 반환하는 메소드

"""


'# __getitem__ 사용 예제 : 1, 2번 코드만 다르고 같은 기능함'
class Custom_Data_1(Dataset):
    def __init__(self, x_q, x_k, y_data):
        self.x_q = x_q.view(-1,1,28,28)
        self.x_k = x_k.view(-1,1,28,28)
        self.y_data = y_data

        self.y_len = self.y_data.shape[0]

    def __getitem__(self, index):
        x_ = [self.x_q[index], self.x_k[index]]
        return x_, self.y_data[index]

    def __len__(self):
        return self.y_len

class Custom_Data_2(Dataset):
    def __init__(self, x_q, x_k, y_data):
        self.x_q = x_q.view(-1,1,28,28)
        self.x_k = x_k.view(-1,1,28,28)
        self.y_data = y_data

        self.y_len = self.y_data.shape[0]

    def __getitem__(self, index):
        x_q, x_k = self.x_q[index], self.x_k[index]
        return [x_q,x_k], self.y_data[index]

    def __len__(self):
        return self.y_len


x_1 = torch.rand(300,28,28)
x_2 = torch.zeros(300,28,28)

y = torch.zeros(300,)


trainset = Custom_Data_2(x_1, x_2, y)
trainloader = DataLoader(trainset, batch_size=32, shuffle=True)


for data,target in trainloader :

    a_1 = data[0]
    a_2 = data[1]
    b = target

    break


train_x, train_y = next(iter(trainloader))



