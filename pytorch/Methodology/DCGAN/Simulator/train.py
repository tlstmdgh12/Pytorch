import os
import torch
import torch.nn as nn
import numpy as np
import torch.optim as optim
from torch.utils.data import Dataset,DataLoader
import pytorch.Methodology.DCGAN.Simulator.utils as util
import pytorch.Methodology.DCGAN.Simulator.models as model
from sklearn.naive_bayes import GaussianNB
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix,f1_score,roc_auc_score

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

class Gan_Custom_data(Dataset):
    def __init__(self,x_data):
        self.x_data = x_data.reshape(-1,1,10240)
        self.x_data = torch.FloatTensor(self.x_data)         # FloatTensor = 32비트의 부동 소수점 꼴의 텐서 자료형
        self.len = self.x_data.shape[0]

    def __getitem__(self, index):                       # __getitem__ : 인스턴스 인덱스 접근 method
        return self.x_data[index]

    def __len__(self):                                  # __len__(self) : 인스턴스의 리스트 길이를 반환하는 함수
        return self.len

class Custom_data(Dataset):
    def __init__(self,x_data, y_data):
        self.x_data = x_data.reshape(-1,1,10240,1)
        self.x_data = torch.FloatTensor(self.x_data)         # FloatTensor = 32비트의 부동 소수점 꼴의 텐서 자료형
        self.y_data = torch.LongTensor(y_data)          # LongTensor = 64비트의 부호 있는 정수 꼴의 텐서 자료형
        self.len = self.y_data.shape[0]

    def __getitem__(self, index):                       # __getitem__ : 인스턴스 인덱스 접근 method
        return self.x_data[index],self.y_data[index]

    def __len__(self):                                  # __len__(self) : 인스턴스의 리스트 길이를 반환하는 함수
        return self.len


def DCGAN_train(Tr_x,Tr_y,signal_type,batch_size_,device,net_D,net_G,lr_,epochs,net_G_dir,
                model_name,generated_num):

    index_ = np.where(Tr_y==signal_type)

    Gan_tr_x = Tr_x[index_]

    trainset = Gan_Custom_data(Gan_tr_x)
    trainloader = DataLoader(trainset, batch_size=batch_size_, shuffle=True)

    criterion = nn.BCELoss()
    criterion = criterion.to(device)

    d_optim = torch.optim.Adam(net_D.parameters(), lr=lr_)
    g_optim = torch.optim.Adam(net_G.parameters(), lr=lr_)

    fixed_noise = torch.randn(batch_size_, 128, 1, device=device) # 128 -> latent vector size

    '# Train DCGAN'
    for epoch in range(epochs):
        for step, data in enumerate(trainloader):

            real_signal = data.to(device)
            batch_size = real_signal.size(0)

            real_label = torch.full((batch_size,), 1., dtype=torch.float, device=device)
            fake_label = torch.full((batch_size,), 0., dtype=torch.float, device=device)

            ### train netG ####-------------------
            net_G.zero_grad()

            #latent variable(z)
            z = torch.randn(batch_size, 128, 1, device=device)  # 128 -> latent vector size
            fake = net_G(z)

            # label.fill_(1.)   #real_label = 1.
            output = net_D(fake).view(-1)
            errG = criterion(output, real_label) #일반 dcgan
            # errG = criterion2(output, label)*0.5  #lsgan
            errG.backward()
            g_optim.step()

            ### train netD ###-------------
            net_D.zero_grad()

            output = net_D(real_signal).view(-1)
            errD_real = criterion(output, real_label)   # 일반 dcgan
            # errD_real = criterion2(output, label)     # lsgan
            D_x = output.mean().item()                  # D_x -> D(x)

            # label.fill_(0.)                           # fake_label = 0.
            output = net_D(fake.detach()).view(-1)
            errD_fake = criterion(output, fake_label)   # 일반 dcgan
            # errD_fake = criterion2(output, label)     # lsgan
            D_G_z = output.mean().item()                # D_G_z1 = D(G(Z))의 output

            errD = (errD_real + errD_fake)/2            # 일반 dcgan
            # errD = (errD_real + errD_fake)*0.5        # lsgan
            errD.backward()

            d_optim.step()

        # if epoch % 2 ==0 :
        # print('[%d/%d]   \tLoss_D: %.3f\tLoss_G: %.3f\tD(x): %.3f\tD(G(z)): %.3f'
        #          % (epoch, epochs, errD.item(), errG.item(), D_x, D_G_z))
        if epoch % 10 ==0 :
            print(f'signal_type:{signal_type} epoch:{epoch}   Loss_D:{errD.item():.3f}   Loss_G:{errG.item():.3f}'
                  f'  D(x):{D_x:.3f}   D(G(z)):{D_G_z:.3f}')
        # model 저장
    # net_G_path = os.path.join(net_G_dir,'signal_type')

    if not os.path.exists(net_G_dir):
        os.makedirs(net_G_dir)

    torch.save(net_G.state_dict(), os.path.join(net_G_dir, model_name))

    '# Oversampling'
    # model_state_dict = torch.load(net_G_dir, map_location=device)
    # net_G.load_state_dict(model_state_dict)

    net_G_path = os.path.join(net_G_dir, model_name)
    net_G.load_state_dict(torch.load(net_G_path), strict=False)

    Generated_fixed_noise = torch.randn(generated_num, 128, 1, device=device)
    with torch.no_grad():
        net_G.eval()
        G_signal = net_G(Generated_fixed_noise).detach().cpu() #generated signal(made by G)

    generated_x = G_signal.numpy().squeeze()
    generated_y = np.full((len(generated_x),),signal_type)

    return generated_x,generated_y

def Pre_recall_f1(train_loader, test_loader, model, device, learning_rate, epochs):

    # Train -----------------------------------------------------------------------------------------------------------
    loss_ = []
    n = len(train_loader)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(epochs):
        running_loss = 0.0

        for data in train_loader:
            inputs, labels = data[0].to(device), data[1].to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            # loss = criterion(outputs, labels.squeeze(dim=-1)) #squeeze = 차원이 1인건 없앰
            loss = criterion(outputs, labels)  # CIFAR10용
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        loss_.append(running_loss / n)

        print('[%d] Lincls loss: %.3f' % (epoch + 1, running_loss / len(train_loader)))

    # plt.plot(loss_)
    # plt.title('Training loss')
    # plt.xlabel('epoch')
    # plt.show()


    # Eval ------------------------------------------------------------------------------------------------------------

    Y = []
    Pred_Y = []

    with torch.no_grad():
        model.eval()
        for data in test_loader:
            x, y = data[0].to(device), data[1].to(device)
            Y.append(y)
            outputs = model(x)
            pred_y = outputs.max(1, keepdim=True)[1]  # torch.max() -> 최대값과 최대값의 위치반환
            Pred_Y.append(pred_y)

    for i in range(len(Y)):
        Y[i] = Y[i].detach().cpu().numpy().reshape(-1)

    for i in range(len(Pred_Y)):
        Pred_Y[i] = Pred_Y[i].detach().cpu().numpy().reshape(-1)

    Pred_Y = np.concatenate(Pred_Y)
    Y = np.concatenate(Y)
    confusion = confusion_matrix(Y, Pred_Y)
    accuracy = accuracy_score(Y, Pred_Y)

    precision_ma = precision_score(Y, Pred_Y, average='macro')
    recall_ma = recall_score(Y, Pred_Y, average='macro')
    f1_ma = f1_score(Y, Pred_Y, average='macro')

    precision_ma = round(precision_ma, 2)
    recall_ma = round(recall_ma, 2)
    f1_ma = round(f1_ma, 2)

    print('accuracy:%.2f, precision:%.2f, recall:%.2f, f1_score:%.2f' % (accuracy, precision_ma, recall_ma, f1_ma))

    return confusion,precision_ma, recall_ma, f1_ma

def AUROC(x_train, y_train, x_test, y_test):
    clf = OneVsRestClassifier(GaussianNB())

    '# Train -----------------------------------------------------------------------------------------------------------'
    clf.fit(x_train, y_train)

    '# Test -----------------------------------------------------------------------------------------------------------'
    ## y_test to one_hot_vector

    # Only 0th data
    label = y_test[0]

    one_hot_vector = np.zeros(7)
    one_hot_vector[label] = 1

    sum_numpy = one_hot_vector

    # Data after 1st
    for i in range(len(y_test) - 1):
        label = y_test[i + 1]

        one_hot_vector = np.zeros(7)
        one_hot_vector[label] = 1

        sum_numpy = np.concatenate((sum_numpy, one_hot_vector), axis=0)

    y_test_onehotvector = sum_numpy.reshape(-1, 7)

    y_score = clf.predict_proba(x_test)

    auroc = roc_auc_score(y_test_onehotvector, y_score, multi_class='ovr')
    auroc = round(auroc, 2)

    print("AUROC_score: ", auroc)

    return auroc

if __name__ == '__main__':
    data_path = 'D:\\Data\\signal_data\\array\\normalization\\10240'
    net_G_dir = 'C:\\Users\\com\\Desktop\\pytorch\\model\\save\\DCGAN\\decoder'

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    net_D = model.Discriminator3().to(device)
    net_G = model.Generator3().to(device)

    Tr_x, Tr_y, Te_x, Te_y = util.Data_sampling(7, data_path, 1000, 100, 100)

    g_x, g_y = DCGAN_train(Tr_x,Tr_y,1,32,device,net_D,net_G,0.0005,5,net_G_dir,'ex.pth',100)


