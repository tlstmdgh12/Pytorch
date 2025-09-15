import os
from torch.utils.data import TensorDataset
import time
import torch
import torch.nn as nn
import torch.distributions.multivariate_normal as mn
import numpy as np
import math
import pandas as pd
from torch import optim
from torchsummary import summary
from matplotlib import pyplot as plt
import model.structure.CNN as Cnn
import load.Data_load as load
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
torch.cuda.empty_cache() #gpu 캐시 데이터 삭제 - gpu out-of-memory 해결

#Discriminator
class Encoder(nn.Module):
    def __init__(self):
        super(Encoder, self).__init__()
        # convolutional filters, work excellent with signal data
        self.features = nn.Sequential(

            # size 10240->2560
            nn.Conv2d(1, 16, (4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            # nn.BatchNorm2d(16),
            nn.LeakyReLU(0.2, inplace=True),
            # nn.ReLU(True),
            nn.Dropout(0.3),
            nn.MaxPool2d(1, 2),

            #size 2560->640
            nn.Conv2d(16,32,(4,1),stride=(2,1),padding=(1,0), bias=False),
            # nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True),
            # nn.ReLU(True),
            nn.Dropout(0.3),
            nn.MaxPool2d(1, 2),

            #size 640->160
            nn.Conv2d(32, 64, (4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            # nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            # nn.ReLU(True),
            nn.Dropout(0.3),
            nn.MaxPool2d(1, 2),

            # size 160 -> 40
            nn.Conv2d(64, 128,(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            # nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            # nn.ReLU(True),
            nn.Dropout(0.3),
            nn.MaxPool2d(1, 2))

        # final layer is fully connected
        self.fc_z1 = nn.Sequential(nn.Linear(40 * 128, 30)) # 8 -> (class_num + 1(fake 역할))
        self.fc_z2 = nn.Sequential(nn.Linear(40 * 128, 30))


    def forward(self, x):
         x = self.features(x)
         x = x.view(-1, 40 * 128)

         mu = self.fc_z1(x)   # mean vector
         var = self.fc_z2(x)  # standard vector

         return mu,var

#Generator
class Decoder(nn.Module):
    def __init__(self):
        super(Decoder, self).__init__()

        self.fc = nn.Sequential(
            nn.Linear(30, 128 * 40 * 1),
            nn.ReLU())

        # deconvolutional filters, essentially inverse of convolutional filters
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(128, 64, (8, 1), stride=(4, 1), padding=(2, 0), bias=False),
            # nn.BatchNorm2d(64),
            nn.ReLU(True),
            # nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.3),

            nn.ConvTranspose2d(64, 32, (8, 1), stride=(4, 1), padding=(2, 0), bias=False),
            # nn.BatchNorm2d(32),
            nn.ReLU(True),
            # nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.3),

            nn.ConvTranspose2d(32, 16, (8, 1), stride=(4, 1), padding=(2, 0), bias=False),
            # nn.BatchNorm2d(16),
            nn.ReLU(True),
            # nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.3),

            nn.ConvTranspose2d(16, 1, (8, 1), stride=(4, 1), padding=(2, 0), bias=False),
            # nn.Sigmoid())
            nn.Tanh())

    def forward(self, x):
        # print('dec')
        # print('input ',x.size())
        x = self.fc(x)
        x = x.view(-1, 128, 40, 1)
        x = self.deconv(x)
        return x

class Generator(nn.Module):
    def __init__(self):
        super(Generator, self).__init__()

        self.fc = nn.Sequential(
            nn.Linear(30, 128 * 40 * 1),  #latent z의 크기 100 -> 따라서 input (채널수 , 100) , 채널수 상관 x
            nn.ReLU())

        # deconvolutional filters, essentially inverse of convolutional filters
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(128, 64, kernel_size=(8, 1), stride=(4, 1), padding=(2, 0), bias=False),
            # nn.BatchNorm2d(64),
            nn.ReLU(True),
            # nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.3),

            nn.ConvTranspose2d(64, 32, (8, 1), stride=(4, 1), padding=(2, 0), bias=False),
            # nn.BatchNorm2d(32),
            nn.ReLU(True),
            # nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.3),

            nn.ConvTranspose2d(32, 16, (8, 1), stride=(4, 1), padding=(2, 0), bias=False),
            # nn.BatchNorm2d(16),
            nn.ReLU(True),
            # nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.3),

            nn.ConvTranspose2d(16, 1, (8, 1), stride=(4, 1), padding=(2, 0), bias=False),
            # nn.Sigmoid())
            nn.Tanh())

    def forward(self, x):
        # print('dec')
        # print('input ',x.size())
        x = self.fc(x)
        x = x.view(-1, 128, 40, 1)
        x = self.deconv(x)
        return x

class Discriminator(nn.Module):
    def __init__(self):
        super(Discriminator, self).__init__()
        # convolutional filters, work excellent with signal data
        self.features = nn.Sequential(

            # size 10240->2560
            nn.Conv2d(1, 16, (4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            # nn.BatchNorm2d(16),
            nn.LeakyReLU(0.2, inplace=True),
            # nn.ReLU(True),
            nn.Dropout(0.3),
            nn.MaxPool2d(1, 2),

            #size 2560->640
            nn.Conv2d(16,32,(4,1),stride=(2,1),padding=(1,0), bias=False),
            # nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True),
            # nn.Tanh(),
            # nn.ReLU(True),
            nn.Dropout(0.3),
            nn.MaxPool2d(1, 2),

            #size 640->160
            nn.Conv2d(32, 64, (4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            # nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            # nn.Tanh(),
            # nn.ReLU(True),
            nn.Dropout(0.3),
            nn.MaxPool2d(1, 2),

            # size 160 -> 40
            nn.Conv2d(64, 128,(4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            # nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            # nn.ReLU(True),
            nn.Dropout(0.3),
            nn.MaxPool2d(1, 2))

        # final layer is fully connected
        self.fc_aux = nn.Sequential(nn.Linear(40 * 128, 8)) # 8 -> (class_num + 1(fake 역할))
        self.softmax = nn.LogSoftmax(dim=1)


    def forward(self, x):
         x = self.features(x)

         output = x.view(-1, 40 * 128)
         output = self.fc_aux(output)
         output = self.softmax(output)

         return x,output

#data load
def data_loader(major_size, s_minor_size, w_minor_size, batch_size, seed):
    os.chdir('D:/Data/signal_data')
    PATH = os.getcwd()
    Major_path = os.path.join(PATH, 'array/normalization/10240')

    Major_x, Major_y = load.ONE_sample_Read(Major_path)

    Major_x = Major_x[:major_size]
    Major_y = Major_y[:major_size]

    # minor 로드 / sample 갯수 10240 - (4850/3000), 5120 - (9700/6000), 2560 -(19400/12000)
    Minor_path = os.path.join(PATH, 'csv/normalization/10240')
    S_Minor_x, S_Minor_y, W_Minor_x, W_Minor_y = load.ONE_mi_sample_Read(Minor_path, 1, s_minor_size, w_minor_size,10240, seed)  # 97,3

    Train_x, Train_y, Test_x, Test_y = Cnn.One_all_data_split(Major_x, Major_y, S_Minor_x, S_Minor_y, W_Minor_x,W_Minor_y, 7, 7, 1)
    trainset, train_loader = Cnn.OneD_Data_trainloader(Train_x, Train_y, batch_size, 1)

    return train_loader


'#Vae ------------------------------------------------------------------------------------------------------------------'

#vae
def Vae(learing_rate,epochs,train_loader,save_loss,latent_size):
    encoder = Encoder().to(device)
    decoder = Decoder().to(device)

    # criterion = nn.CrossEntropyLoss()
    criterion = nn.MSELoss()

    enc_optim = torch.optim.Adam(encoder.parameters(), lr=learing_rate)
    dec_optim = torch.optim.Adam(decoder.parameters(), lr=learing_rate)

    encoder.train()
    decoder.train()

    for epoch in range(epochs):
        losses = 0.0

        for i, (x,y) in enumerate(train_loader):
            encoder.zero_grad()
            decoder.zero_grad()

            x, y = x.to(device), y.to(device) # x = (batch,1,signal_len,1)
            # y_numpy = y.detach().cpu().numpy()

            mu,var = encoder(x) #mu = 평균 / var = 분산
            std = torch.exp(var / 2)
            eps = torch.randn_like(std)
            z = mu + eps * std   #z = (batch_size,100)

            x_hat = decoder(z)

            x_hat_loss = criterion(x_hat,x)
            kl_div = -0.5 * torch.sum(1 + var - mu.pow(2) - var.exp())  # regularization
            loss = x_hat_loss + kl_div

            enc_optim.zero_grad()
            dec_optim.zero_grad()

            loss.backward()

            enc_optim.step()
            dec_optim.step()

            losses +=loss.item()

        losses = losses / len(train_loader)

        if epoch % 10 == 0:
            print('Epoch: {} \t Loss: {:.3f}'.format(epoch, losses))


        if losses < save_loss :
            torch.save(encoder.state_dict(),
                       'C:/Users/com/Desktop/pytorch/model/save/strong_imbalance/GAN/BAGAN/encoder/enc_{}.pth'.format(epoch))
            torch.save(decoder.state_dict(),
                       'C:/Users/com/Desktop/pytorch/model/save/strong_imbalance/GAN/BAGAN/decoder/dec_{}.pth'.format(epoch))

    print('finish')

# multivariate normal distribution(다변량 정규 분포)를 통해 각 class 별로 latent vector 생성
def latent_space(enc_model,train_loader,latent_size):

    encoder = Encoder().to(device)
    os.chdir('C:/Users/com/Desktop/pytorch/model/save/strong_imbalance/GAN/BAGAN/encoder')
    ENC_PATH = os.getcwd()
    # enc_path = os.path.join(ENC_PATH, 'enc_30.pth')
    enc_path = os.path.join(ENC_PATH, enc_model)
    encoder.load_state_dict(torch.load(enc_path), strict=False)
    encoder.eval()

    Z = []

    with torch.no_grad():
        for i in range(7):  # class_num만큼 range
            Z.append(torch.zeros((1, latent_size), dtype=torch.float))  # Z : [class_num, z_dim]

        for i, (input, label) in enumerate(train_loader):
            input = input.to(device)
            mu, log_sigmoid = encoder(input)
            std = torch.exp(log_sigmoid / 2)
            eps = torch.randn_like(std)
            z = mu + eps * std  # (배치 사이즈, 100)
            z = z.view(-1, 1, latent_size)
            # Z = batch2one(Z, label, z, 7)

            for j in range(label.shape[0]):
                Z[label[j]] = torch.cat((Z[label[j]], z[j].cpu()), dim=0)

        for i in range(len(Z)):
            Z[i] = Z[i][1:].reshape(-1, latent_size)

        N = [] #각 class별 다변량 정규 분포 저장

        for i in range(7):  # class_num만큼 range
            label_mean = torch.mean(Z[i][1:], dim=0)
            label_cov = torch.Tensor(np.cov(Z[i][1:][1:].detach().numpy(), rowvar=False))
            m = mn.MultivariateNormal(label_mean, label_cov)  # m = 각 class의 다변량 정규 분포 / label_cov - 공분산
            N.append(m)

        torch.save({'distribution': N}, 'C:/Users/com/Desktop/pytorch/model/save/strong_imbalance/Distribution/distribution.dt')
    print('save_distribution finish')

'#Gan -------------------------------------------------------------------------------------------------------------------'

#각 class별 다변량 정규 분포에서 latent z,mu를 가져옴
def conditional_latent_generator(distribution, class_num, batch):
	class_labels = torch.randint(0, class_num, (batch,), dtype=torch.long)

	fake_z = distribution[class_labels[0].item()].sample((1,))  #class_label에 해당하는 distribution에서 sample 1개 추출
	for c in class_labels[1:]:
		fake_z = torch.cat((fake_z, distribution[c.item()].sample((1,))), dim=0) #fake_z = (batch_size,latent_vector_size)
	return fake_z, class_labels

def Gan_train(epochs,enc_model,dec_model,train_loader,learning_rate,latent_vector_size,save_loss):

    '#1 pre-trained 된 vae 모델 가져오기 ---------------------------------------------------------------------------------'

    G = Generator().to(device)
    D = Discriminator().to(device)

    ##vae의 encoder -----------------------------------------------------------------------------------------------------

    #encoder 경로
    os.chdir('C:/Users/com/Desktop/pytorch/model/save/strong_imbalance/GAN/BAGAN/encoder')
    ENC_PATH = os.getcwd()
    enc_path = os.path.join(ENC_PATH, enc_model)

    ## 학습된 encoder에서 필요한 부분만 가중치 가져오기
    state_e = torch.load(enc_path)

    # 학습된 encoder에서 필요없는 부분은 삭제
    del state_e['fc_z1.0.weight']
    del state_e['fc_z1.0.bias']
    del state_e['fc_z2.0.weight']
    del state_e['fc_z2.0.bias']

    # 학습된 encoder에서 필요한 부분의 가중치는 업데이트해서 가져오기
    state_e.update({'fc_aux.0.weight': D.state_dict()['fc_aux.0.weight']})
    state_e.update({'fc_aux.0.bias': D.state_dict()['fc_aux.0.bias']})

    # encoder의 가중치를 Discriminator에 update
    D.load_state_dict(state_e)

    ##vae의 decoder -----------------------------------------------------------------------------------------------------

    #decdoer의 경로
    os.chdir('C:/Users/com/Desktop/pytorch/model/save/strong_imbalance/GAN/BAGAN/decoder')
    DEC_PATH = os.getcwd()
    dec_path = os.path.join(DEC_PATH, dec_model)

    ## 학습된 decoder의 가중치를 Genarator에 update -----------------------------------------------------------------------
    G.load_state_dict(torch.load(dec_path), strict=False)


    '#2 GAN fine-tunning ------------------------------------------------------------------------------------------------'
    criterion = nn.NLLLoss()
    # criterion = nn.CrossEntropyLoss()

    # optimizerD = optim.Adam(D.parameters(), lr=2e-4, betas=(0.5, 0.999))
    # optimizerG = optim.Adam(G.parameters(), lr=2e-4, betas=(0.5, 0.999))
    optimizerD = optim.Adam(D.parameters(), lr=learning_rate)
    optimizerG = optim.Adam(G.parameters(), lr=learning_rate)

    D.train()
    G.train()

    total_real = 0
    total_fake = 0
    correct_real = 0
    correct_fake = 0

    for epoch in range(epochs):
        for i, (x, label) in enumerate(train_loader):
            # Update 'D' : max log(D(x)) + log(1-D(G(z)))
            batch_size = x.size(0)
            fake_num = math.ceil(batch_size / 7)  # For each batch, 1/(n+1) of total images are fake
            distribution = torch.load('C:/Users/com/Desktop/pytorch/model/save/strong_imbalance/Distribution/distribution.dt')['distribution']

            conditional_z, z_label = conditional_latent_generator(distribution, 7, batch_size)
            z_label = z_label.to(device)

            label = label.to(device)
            real_label = label.long().squeeze().to(device)  # "squeeze" : [batch, 1] --> [batch] ... e.g) [1,2,3,4...]
            real_signal = x.to(device)

            D_output1, D_real = D(real_signal)
            D_loss_real = criterion(D_real, real_label)

            noise = conditional_z[0:fake_num].view(-1,1,latent_vector_size)
            noise = noise.to(device)

            fake_label = torch.LongTensor(batch_size)
            fake_label.resize_(noise.shape[0]).fill_(7)
            fake_label=fake_label.to(device)

            fake = G(noise)
            D_output2, D_fake = D(fake.detach())
            D_loss_fake = criterion(D_fake, fake_label)

            D_loss = (D_loss_real + D_loss_fake)/2
            D.zero_grad()
            # G.zero_grad()
            D_loss.backward()
            optimizerD.step()

            #train G
            noise = conditional_z.view(-1,1,latent_vector_size)
            noise = noise.to(device)
            fake = G(noise)
            D_output, D_fake = D(fake)
            G_loss = criterion(D_fake, z_label)

            # D.zero_grad()
            G.zero_grad()
            G_loss.backward()
            optimizerG.step()

            pred_real = torch.max(D_real.data, 1)[1].to(device) #tensor가 가장 큰 것 = 가장 확률 높음, 그 tensor의 index 반환
            pred_fake = torch.max(D_fake.data, 1)[1].to(device)

            total_real += label.size(0)
            total_fake += z_label.size(0)

            correct_real += (pred_real == label).sum().item()
            correct_fake += (pred_fake == z_label).sum().item()

        print('[%d/%d]\tLoss_D: %.3f\tLoss_G: %.3f' % (epoch, epochs, D_loss.item(), G_loss.item() ))

        '#3 Save generator model---------------------------------------------------------------------------------------'
        if G_loss < save_loss :
            # torch.save(netG.state_dict(), 'C:/Users/com/Desktop/pytorch/GAN/models/ONEGAN/10240/WOD/dcgan_netG_{}.pth'.format(epoch))
            os.chdir('C:/Users/com/Desktop/pytorch/model/save/strong_imbalance/GAN/BAGAN/Generator')
            PATH = os.getcwd()
            model_name = 'BAGAN_G_{}.pth'.format(epoch)
            save_model_path = os.path.join(PATH, model_name)
            torch.save(G.state_dict(), save_model_path)
            # torch.save(netD.state_dict(), '/GAN/models/ONEGAN/dcgan_netD_{}.pth'.format(epoch))

        '#4 Save generated img ---------------------------------------------------------------------------------------'
        with torch.no_grad():
            fake_signal = G(noise).detach().cpu()
            f, a = plt.subplots(2, 2, figsize=(5, 5))
            for i in range(2):
                for j in range(2):
                    a[i][j].plot(fake_signal[i * 2 + j].view(-1))
                    a[i][j].set_xticks(())
                    a[i][j].set_yticks(())

            plt.ioff()
            # plt.savefig('C:/Users/com/Desktop/pytorch/GAN/image/1D/10240/WOD/epoch_%d.png' % epoch,dpi=100)

            os.chdir('C:/Users/com/Desktop/pytorch/image/GAN/BAGAN')
            PATH = os.getcwd()
            img_name = 'epoch_{}.png'.format(epoch)
            save_img_path = os.path.join(PATH, img_name)
            plt.savefig(save_img_path, dpi=100)
            # plt.savefig('C:/Users/com/Desktop/pytorch/GAN/image/1D/10240/WOD/epoch_{}.png' .format(epoch), dpi=100)
            plt.close()
    print('BAGAN train finish')

'# Generate -------------------------------------------------------------------------------------------------------------'

#원하는 class(type)별로 latent 생성
def Conditional_latent_space(class_type, class_num):
    distribution = torch.load('C:/Users/com/Desktop/pytorch/model/save/strong_imbalance/Distribution/distribution.dt')['distribution']
    class_labels = torch.randint(class_type, class_type + 1, (class_num,), dtype=torch.long)
    fake_z = distribution[class_labels[0].item()].sample((1,))

    for i in class_labels[1:]:
        fake_z = torch.cat((fake_z, distribution[i.item()].sample((1,))), dim=0)

    return fake_z, class_labels

#각 class별로 생성된 latent로 Generate 진행
def Save_csv(sample_num,class_type,signal_name,model_name,latent_size):
    #모델 불러오기
    G = Generator().to(device)

    os.chdir('C:/Users/com/Desktop/pytorch/model/save/strong_imbalance/GAN/BAGAN/Generator')
    PATH = os.getcwd()
    load_path = os.path.join(PATH, model_name)

    model_state_dict = torch.load(load_path, map_location=device)
    G.load_state_dict(model_state_dict)

    fake_z, z_label = Conditional_latent_space(class_type, sample_num)

    noise = fake_z.view(-1, 1, latent_size)
    noise = noise.to(device)

    # 불러온 모델 사용하여 signal 생성하고 csv로 저장 ------------------------------------------------------------------------
    with torch.no_grad():
        G.eval()
        fake_signal = G(noise).detach().cpu()

    fake_signal = fake_signal.numpy().squeeze()

    for i in range(len(fake_signal[:, 0])):
        df = pd.DataFrame(fake_signal[i])

        os.chdir('C:/Users/com/Desktop/pytorch/generated_csv/BAGAN')
        PATH = os.getcwd()
        csv_name = 'BAGAN_signal_{}.csv'.format(i)
        save_csv_path = os.path.join(PATH, signal_name, csv_name)

        df.to_csv(save_csv_path, index=False)
        # df.to_csv('C:/Users/com/Desktop/pytorch/GAN/generative_csv/10240/WOD/gan_signal_{}.csv'.format(i), index=False)

    print(signal_name,'save csv finish')


' 안쓰는 거--------------------------------------------------------------------------------------------------------------'

def batch2one(Z, y, z, class_num):
	for i in range(y.shape[0]):
		Z[y[i]] = torch.cat((Z[y[i]], z[i].cpu()), dim=0) # Z[label][0] should be deleted
	return Z

#G가 만들어낸 csv파일 저장
# def save_csv():
#

# G = Generator().to(device)
# D = Discriminator().to(device)
#
# summary(D, input_size=(1,10240,1))
# summary(G, input_size=(1,1,50))










