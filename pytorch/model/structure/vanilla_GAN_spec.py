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
from torchvision import datasets, transforms
from PIL import Image
import imageio
import pickle

#OverflowError: cannot serialize a bytes object larger than 4 GiB
#pickle.dump(d, open("file", 'w'), protocol=4)
#RuntimeError: CUDA out of memory 해결방안
import gc
gc.collect()
torch.cuda.empty_cache()

#텐서 이미지 저장
#torchvision.utils.save_image( 이미지 텐서 변수, 저장 경로)

#토치에서 tensor 연산에 gpu 사용 할당하기
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# 폴더 안의 파일 불러오기---------------------
def Spectrogram_Data_Read(data_path):
#    os.chdir('D:/spec_1sec')  # 경로를 입력하세요
    os.chdir(data_path)

#    path = 'D:/spec_1sec\*'  # 상위 폴더 경로 설정
    path = data_path+'\*'
    folder_list = glob.glob(path)  # 폴더 리스트 설정

    file = []

    for i in range(len(folder_list)):
        file_path = folder_list[i] + '\*'
        file.append(glob.glob(file_path))  # file에 각 폴더 별 csv파일 불러오기

    start_time = time.time()

    data = []

    for i in range(len(file)):

        for j in range(len(file[i])):

            if file[i][j].endswith('.csv'):
                df = pd.read_csv(file[i][j], header=None)
                df_1 = df.iloc[1:, 1:]
                data.append(df_1)

                test_time = time.time() - start_time
                print("현재 불러오는 Dataset ... ", str(i+1), '번째', str(j+1), "Dataset ...")
                print("Testing Time .... ", test_time)
    return data

def Spectrogram_Data_sample_Read(data_path,file_sample_size):
#    os.chdir('D:/spec_1sec')  # 경로를 입력하세요
    os.chdir(data_path)

#    path = 'D:/spec_1sec\*'  # 상위 폴더 경로 설정
    path = data_path+'\*'
    folder_list = glob.glob(path)  # 폴더 리스트 설정

    file = []

    for i in range(len(folder_list)):
        file_path = folder_list[i] + '\*'
        file.append(glob.glob(file_path))  # file에 각 폴더 별 csv파일 불러오기

    start_time = time.time()

    data = []

    for i in range(len(file)):

        file_random=[]

        for j in range(file_sample_size):
            ex = random.randint(1, len(file[i])-1)   #폴더 안의 파일을 랜덤으로 추출 / list는 0부터 세기 때문에 -1해야됨
            while ex in file_random:
                ex = random.randint(1, len(file[i])-1) # ex : 1~ (폴더 안의 파일 갯수)의 정수 값을 랜덤으로 가짐
            file_random.append(ex)

            if file[i][ex].endswith('.csv'):
                df = pd.read_csv(file[i][ex], header=None)
                df_1 = df.iloc[1:, 1:]
                data.append(df_1)

                test_time = time.time() - start_time
                print("현재 불러오는 Dataset ... ", str(i+1), '번째', str(j+1), "Dataset ...")
    #            print("소요된 시간 .... ", test_time)
                print('소요된 시간 .... {:.3f}'.format(test_time))
    return data

class Generator(nn.Module):
    def __init__(self):
        super(Generator,self).__init__()
        self.n_features = 128
        self.n_out = 1*256*256
        self.linear = nn.Sequential(
                nn.Linear(self.n_features,256),
#                nn.LeakyReLU(0.2),  # (0.2) = 기울기
                nn.Tanh(),
                nn.Linear(256,512),
                nn.Tanh(),
#                nn.LeakyReLU(0.2),
                nn.Linear(512, 1024),
                nn.Tanh(),
                # nn.LeakyReLU(0.2),
                # nn.Linear(1024*2, 1024*4),
 #               nn.LeakyReLU(0.2),
                nn.Linear(1024, 2048),
                nn.Tanh(),
                nn.Linear(2048, self.n_out),
                nn.Tanh())

    def forward(self, x):
        x=self.linear(x)
        x=x.view(-1,1,256,256) # input x(128차원 벡터)가 정의된 linear를 거쳐 (256*256)의 이미지로 output
        return x

class Discriminator(nn.Module):
    def __init__(self):
        super(Discriminator,self).__init__()
        self.n_in = 1*256*256
        self.n_out = 1
        self.linear = nn.Sequential(
                    nn.Linear(self.n_in, 1024),
                    nn.Tanh(),                      #원래 nn.LeakyReLU(0.2),
                    nn.Dropout(0.3),

                    nn.Linear(1024, 512),
                    nn.Tanh(),
                    nn.Dropout(0.3),

                    # nn.Linear(1024*2, 1024),
                    # nn.LeakyReLU(0.2),
                    # nn.Dropout(0.3),

                    nn.Linear(512, 256),
                    nn.Tanh(),
                    nn.Dropout(0.3),

                    nn.Linear(256, self.n_out),
                    nn.Sigmoid())

    def forward(self, x):
        x = x.view(-1, 1*256*256)  # -> flatten 역할
        x = self.linear(x)
        return x

# latent variable 및 label 정의
def noise(n,n_features=128):
    data = 255*(torch.randn(n, n_features))
    return data.to(device)

def label_ones(size):
    data = torch.ones(size,1)
    return data.to(device)

def label_zeros(size):
    data = torch.zeros(size,1)
    return data.to(device)

# D 학습 함수 정의 - D 학습(G를 거쳐 생성된 fake data는 D를 거쳤을 때 0, real data는 1로 판단하도록 학습)
def train_discriminator(optimizer, real_data, fake_data):
    n = real_data.size(0)
    optimizer.zero_grad()  #그래디언트를 0으로 초기화하는 목적 -> 토치의 미분값이 누적되는 특징을 막기 위해서
    prediction_real = discriminator(real_data)
    d_loss = criterion(prediction_real, label_ones(n))
    prediction_fake = discriminator(fake_data)
    g_loss = criterion(prediction_fake,label_zeros(n))
    loss = d_loss + g_loss
    loss.backward()
    optimizer.step()
    return loss.item() #tensor.item() -> tensor에 저장된 값 그자체만 가져오는 방법

# G 학습 함수 정의 - G 학습(G를 거쳐 생성된 fake data가 D를 거쳤을 때 1로 판단하도록 학습)
def train_generator(optimizer, fake_data):
    n = fake_data.size(0)  # n = batch size
    optimizer.zero_grad()
    prediction = discriminator(fake_data)
    loss = criterion(prediction, label_ones(n))
    loss.backward()
    optimizer.step()
    return loss.item()

#===========================================================================================

#데이터 조금만 가져오기
#Spectrogram_Ex_Data = Spectrogram_Data_Ex_Read('D:/spec_1sec',1000)

#데이터 불러오기
Spectrogram_Data_sample = Spectrogram_Data_sample_Read('D:/spec_1sec',100)  # 파일별 샘플 사이즈
Spectrogram_Data_sample_array = np.array(Spectrogram_Data_sample)
Spectrogram_Data_sample_array = Spectrogram_Data_sample_array.reshape(Spectrogram_Data_sample_array.shape[0], 256, 256,1).astype('float32')  # 채널 = 1로 하려고 reshape
#Spectrogram_Data_sample_array = (Spectrogram_Data_sample_array - 127.5) / 127.5  # 이미지를 [-1, 1]로 정규화->-1~1 또는 0~1이 gan 성능 좋음

#trainloader = DataLoader(Spectrogram_Data_sample_array, num_workers=4 ,batch_size=64, shuffle=True, pin_memory=True)
trainloader = DataLoader(Spectrogram_Data_sample_array, batch_size=32, shuffle=True)

# 모델 정의
generator = Generator().to(device)
discriminator = Discriminator().to(device)

# 손실 함수 및 최적화 기법 정의
g_optim = optim.Adam(generator.parameters(), lr= 2e-4)
d_optim = optim.Adam(discriminator.parameters(), lr= 2e-4)
epoch_g_losses = []   # 설정한 epoch마다 loss 값 저장
epoch_d_losses = []
test_images = []        # 설정한 epoch마다 test_input을 g에 넣어 생성된 이미지를 test_imags에 저장 / test_images = [img1, img2 ,,,,,]
criterion = nn.BCELoss()

# 모델 학습
test_noise=noise(16)
test_len = len(test_noise)
batch_size_len = len(trainloader)   # len(trainloader) = 전체 데이터/batch size
sample_size = len(Spectrogram_Data_sample_array)  # 이미지 이름

test_start_time = time.time()

for epoch in range(301):
    g_loss = 0.0
    d_loss = 0.0
    for data in trainloader:
        real_imgs=data
        n=len(real_imgs)    # n = batch size
        fake_data = generator(noise(n)).detach() #detach()-> 불필요한 requires_grad를 비활성화함
        real_data = real_imgs.to(device)
        d_loss+=train_discriminator(d_optim,real_data,fake_data)
        fake_data = generator(noise(n))
        g_loss+=train_generator(g_optim,fake_data)

    if epoch % 10 == 0:
        #test input으로 모델 검증
        test_img = generator(test_noise).detach().cpu()  # img = G의 성능을 확인하기 위한 test용 이미지
        # img = make_grid(img)
        test_images.append(test_img)
        epoch_g_losses.append(g_loss/batch_size_len)
        epoch_d_losses.append(d_loss/batch_size_len)
        print('epoch{}:g_loss {:.3f} d_loss {:.3f}\r'.format(epoch, g_loss/batch_size_len, d_loss/batch_size_len)) #3f ->소수점 셋째자리까지
#        torchvision.utils.save_image(test_img,'C:/Users/com/Desktop/pytorch/image/vanila_gan_spec_image/image_at_epoch_{:04d}.png'.format(epoch))
        #이미지 한번에 찍기
        rows = int(test_len**(1/2))
        cols = int(test_len**(1/2))
        axes=[]

        fig=plt.figure()

        for i in range(rows*cols):
            axes.append( fig.add_subplot(rows, cols, i+1) )
            # subplot_title=("Subplot"+str(a))
            # axes[-1].set_title(subplot_title)
            plt.imshow(test_img[i][0])
            plt.axis('off')

        plt.savefig('C:/Users/com/Desktop/pytorch/image/vanila_gan_spec_image/sample_len_at_epoch_{:04d}_{:04d}.png'.format(sample_size,epoch))
        plt.close()

total_time = time.time()-test_start_time
print(total_time/60,'분')

# plot
plt.figure(figsize=(20,10))
plt.plot(epoch_g_losses)
plt.plot(epoch_d_losses)
plt.legend(['generator','discriminator'])
plt.title('Loss')
plt.savefig('C:/Users/com/Desktop/pytorch/image/vanila_gan_spec_image/gan_loss.png')


## 참고자료 ------------------------------------------

# 모델 저장 - 파라미터만 저장
torch.save(discriminator.state_dict(), 'C:/Users/com/Desktop/pytorch/GAN/models/vanila_gan_spec_disc.pth')
torch.save(generator.state_dict(), 'C:/Users/com/Desktop/pytorch/GAN/models/vanila_gan_spec.pth')

# 모델 저장 - 모델 전체 저장
# torch.save(model, 'model.pt')


# #Original Spectrogram 이미지 저장
# for i in range(len(Spectrogram_Data_sample_array)):
#     fig = plt.figure()
#     plt.imshow(Spectrogram_Data_sample_array[i])
#     plt.savefig('C:/Users/com/Desktop/pytorch/image/original_image/Spectrogram_{:04d}.png'.format(i))
#     plt.close(fig)

# # tensor -> 이미지
# tf = transforms.ToPILImage()
# img_ex = tf(img[10])
# img_ex.show()
#
#
# img_numpy = img.numpy()
# img_numpy_trans=img_numpy.transpose(1,2,0)
#
# total_time = time.time()-start_time
# print(total_time/60,'분')


#list 중복 체크
def unique(l):
    if len(l)==len(set(l)):
        print("The List is Unique!")
        return True
    else:
        print("The List is Not Unique!")
        return False
