import Methodology.CGAN.Simulator.utils as util
import os
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import Methodology.CGAN.Simulator.models as model
from torch.utils.data import Dataset,DataLoader
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

Tr_Te_ratio = 7
data_path = 'D:\\Data\\signal_data\\array\\normalization\\10240'
mj_num = 100
s_mi_num = 10
w_mi_num = 10
sample_len = 10240
epochs = 10
Tr_batch_size=32
model_name = 'ex.pth'
generated_num =10
class_condition = 1
G = model.Generator2().to(device)
D = model.Discriminator2().to(device)
Tr_x, Tr_y, Te_x, Te_y = util.Data_sampling(Tr_Te_ratio, data_path, mj_num, s_mi_num, w_mi_num)

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

class Custom_data(Dataset):
    def __init__(self,x_data, y_data):
        self.x_data = torch.FloatTensor(x_data)         # FloatTensor = 32비트의 부동 소수점 꼴의 텐서 자료형
        self.x_data = self.x_data
        self.y_data = torch.LongTensor(y_data)          # LongTensor = 64비트의 부호 있는 정수 꼴의 텐서 자료형
        self.len = self.y_data.shape[0]

    def __getitem__(self, index):                       # __getitem__ : 인스턴스 인덱스 접근 method
        return self.x_data[index],self.y_data[index]

    def __len__(self):                                  # __len__(self) : 인스턴스의 리스트 길이를 반환하는 함수
        return self.len

def weights_init(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find('BatchNorm') != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)

def Train_and_save(Tr_x, Tr_y, Tr_batch_size, netG, netD, sample_len, epochs, model_name):

    '#1 Setting---------------------------------------------------------------------------------------------------------'
    Tr_x = Tr_x.reshape(-1, 1, 10240, 1)  # (batch_size,channel,h,w)

    trainset = Custom_data(Tr_x, Tr_y)
    train_loader = DataLoader(trainset, batch_size=Tr_batch_size, shuffle=True)

    netD.apply(weights_init)
    netG.apply(weights_init)

    criterion = nn.BCELoss()

    optimizerD = optim.Adam(netD.parameters(), lr=1e-4, betas=(0.5, 0.999))
    optimizerG = optim.Adam(netG.parameters(), lr=1e-4, betas=(0.5, 0.999))
    # optimizerD = optim.Adam(netD.parameters(), lr=1e-4)
    # optimizerG = optim.Adam(netG.parameters(), lr=1e-4)

    # G의 input이 될 condition variable(labels) 생성기 - size(7,7)
    onehot = torch.zeros(7, 7).scatter_(1, torch.tensor([0, 1, 2, 3, 4, 5, 6]).view(7, 1), 1)  # scatter_()

    # D의 input이 될 condition variable(labels) 생성기 - size(6,6,10240)
    fill = torch.zeros([7, 7, sample_len])
    for i in range(7):
        fill[i, i, :] = 1


    '#2 Train GAN ------------------------------------------------------------------------------------------------------'
    loss_D = []
    loss_G = []
    D_X = []
    D_G_Z = []

    for epoch in range(epochs):
        for x, y_labels in train_loader:

            '##2-1 real_signal과 그와 대응되는 condition(y) 생성 -----------------------------------------------------------'
            real_signal = x.to(device)
            real_signal = real_signal.view(-1, 1, sample_len)  # real_signal=(batch_size, 1, sample_len)

            real_signal_condition = fill[y_labels].to(device)  # real_signal_condition = (batch_size, 클래스 갯수, sample_len)

            batch_size = real_signal.size(0)

            real_label = torch.full((batch_size,), 1., dtype=torch.float, device=device)
            fake_label = torch.full((batch_size,), 0., dtype=torch.float, device=device)

            '##2-2 fake에 해당되는 latent variable과 그와 대응되는 condition(y) 생성------------------------------------------'

            ### latent variable(z), ramdom condition(y)
            z = torch.randn(batch_size, 100, 1, device=device)
            condition_gen = (torch.rand(batch_size, 1) * 7).type(torch.LongTensor).squeeze() #배치 사이즈만큼 condition(label) 랜덤으로 생성

            ### condition_gen(ramdom condition(y))을 G에 들어갈 수 있는 shape으로 변형 -> shape(batch_size,클래스 갯수,1)
            G_condition = onehot[condition_gen].to(device)
            G_condition = G_condition.view(-1, 7, 1)

            ### condition_gen(ramdom condition(y))을 D에 들어갈 수 있는 shape으로 변형-> shape(batch_size,클래스 갯수,10240)
            D_condition = fill[condition_gen].to(device)

            '##2-3 train netD -------------------------------------------------------------------------------------------'
            netD.zero_grad()

            output = netD(real_signal, real_signal_condition).view(-1)
            errD_real = criterion(output, real_label)
            D_x = output.mean().item()  # D_x -> D(x)

            fake_signal = netG(z, G_condition)
            output = netD(fake_signal.detach(), D_condition).view(-1)
            errD_fake = criterion(output, fake_label)
            D_G_z = output.mean().item()  # D_G_z1 = D(G(Z))의 output

            errD = (errD_real + errD_fake) / 2  # 일반 dcgan
            errD.backward()

            optimizerD.step()

            '##2-4 train netG -------------------------------------------------------------------------------------------'
            netG.zero_grad()

            output = netD(fake_signal, D_condition).view(-1)
            # loss log(D(G(z)))
            errG = criterion(output, real_label)
            # save values for plots
            errG.backward()
            optimizerG.step()

        loss_D.append(round(errD.item(),2))
        loss_G.append(round(errG.item(),2))
        D_X.append(round(D_x,2))
        D_G_Z.append(round(D_G_z,2))

        print('[%d/%d]\tLoss_D: %.3f\tLoss_G: %.3f\tD(x): %.3f\tD(G(z)): %.3f'
              % (epoch+1, epochs, errD.item(), errG.item(), D_x, D_G_z))

        '#3 Save generator model---------------------------------------------------------------------------------------'

        # torch.save(netG.state_dict(), 'C:/Users/com/Desktop/pytorch/GAN/models/ONEGAN/10240/WOD/dcgan_netG_{}.pth'.format(epoch))
        os.chdir('C:/Users/com/Desktop/pytorch/model/save/CGAN')
        PATH = os.getcwd()
        # model_name = 'cGAN_netG_{}.pth'.format(epoch)
        save_model_path = os.path.join(PATH, model_name)

    torch.save(netG.state_dict(), save_model_path)
def Oversamp_signal(generated_num, class_condition, netG, model_name):

    # G의 input이 될 condition variable(labels) 생성기 - size(6,6)
    onehot = torch.zeros(7, 7).scatter_(1, torch.tensor([0, 1, 2, 3, 4, 5, 6]).view(7, 1), 1)  # scatter_()

    # latent variable(z)
    z = torch.randn(generated_num, 100, 1, device=device)  # sample_num = 생성 갯수

    # random condition(y)
    condition_gen = (np.full(generated_num, 1) * class_condition).squeeze()   # condition(signal type label 순서) = SB(1),SI(2),SOD(3),WB(4),WI(5),WOD(6)
    condition_gen = torch.Tensor(condition_gen).type(torch.LongTensor)

    # condition_gen(ramdom condition(y))을 G에 들어갈 수 있는 shape으로 변형
    G_y = onehot[condition_gen].to(device)
    G_y = G_y.view(-1, 7, 1)

    # 모델 불러오기
    model_G = netG

    os.chdir('C:/Users/com/Desktop/pytorch/model/save/CGAN')
    PATH = os.getcwd()
    load_path = os.path.join(PATH,model_name)

    model_state_dict = torch.load(load_path, map_location=device)
    model_G.load_state_dict(model_state_dict)

    # 불러온 모델 사용하여 signal 생성하고 csv로 저장 ------------------------------------------------------------------------
    with torch.no_grad():
        model_G.eval()
        generated_signal = model_G(z, G_y).detach().cpu()

    generated_signal = generated_signal.numpy().squeeze()
    generated_y = np.full((generated_num,), class_condition)

    return generated_signal, generated_y

Train_and_save(Tr_x, Tr_y, Tr_batch_size, G, D, sample_len, epochs, model_name)
generated_x, generated_y = Oversamp_signal(generated_num, class_condition, G, model_name)

Sum_Train_x = np.concatenate((Tr_x, generated_x))
Sum_Train_y = np.concatenate((Tr_y, generated_y))


'# Oversampling'

condition = 1
onehot = torch.zeros(7, 7).scatter_(1, torch.tensor([0, 1, 2, 3, 4, 5, 6]).view(7, 1), 1)  # scatter_()

z = torch.randn(10, 100, 1, device=device)  # sample_num = 생성 갯수

condition_gen = (np.full(10, condition) * 1).squeeze()  # condition(signal type label 순서) = SB(1),SI(2),SOD(3),WB(4),WI(5),WOD(6)
condition_gen = torch.Tensor(condition_gen).type(torch.LongTensor)

# condition_gen(ramdom condition(y))을 G에 들어갈 수 있는 shape으로 변형
G_y = onehot[condition_gen].to(device)
G_y = G_y.view(-1, 7, 1)

G = model.Generator2().to(device)

os.chdir('C:/Users/com/Desktop/pytorch/model/save/CGAN')
PATH = os.getcwd()
load_path = os.path.join(PATH, 'cGAN_netG_9.pth')

model_state_dict = torch.load(load_path, map_location=device)
G.load_state_dict(model_state_dict)

# 불러온 모델 사용하여 signal 생성하고 csv로 저장 ------------------------------------------------------------------------
with torch.no_grad():
    G.eval()
    generated_signal = G(z, G_y).detach().cpu()

generated_signal = generated_signal.numpy().squeeze()
generated_y = np.full((10,),condition)
