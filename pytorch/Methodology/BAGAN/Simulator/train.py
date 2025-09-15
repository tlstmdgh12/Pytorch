import collections
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset
import numpy as np
import torch.optim as optim
import torch.distributions.multivariate_normal as mn
from torch.utils.data import Dataset,DataLoader
import time
import os
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix,f1_score,roc_auc_score
from torchsummary import summary
from sklearn.naive_bayes import GaussianNB
from sklearn.multiclass import OneVsRestClassifier
import pytorch.Methodology.BAGAN.Simulator.model as model

class Custom_data(Dataset):
    def __init__(self,x_data, y_data):
        self.x_data = x_data.reshape(-1,1,10240,1)
        self.x_data = torch.FloatTensor(self.x_data)    # FloatTensor = 32비트의 부동 소수점 꼴의 텐서 자료형
        self.y_data = torch.LongTensor(y_data)          # LongTensor = 64비트의 부호 있는 정수 꼴의 텐서 자료형
        self.len = self.y_data.shape[0]

    def __getitem__(self, index):                       # __getitem__ : 인스턴스 인덱스 접근 method
        return self.x_data[index],self.y_data[index]

    def __len__(self):                                  # __len__(self) : 인스턴스의 리스트 길이를 반환하는 함수
        return self.len


def VAE_train(Tr_x, Tr_y, encoder, decoder, device, vae_batch, vae_lr, vae_ep, enc_dec_dir, enc_model, dec_model):
    trainset = Custom_data(Tr_x, Tr_y)
    trainloader = DataLoader(trainset, batch_size=vae_batch, shuffle=True)

    criterion = nn.MSELoss()
    enc_optim = torch.optim.Adam(encoder.parameters(), lr=vae_lr)
    dec_optim = torch.optim.Adam(decoder.parameters(), lr=vae_lr)

    encoder.train()
    decoder.train()

    for epoch in range(vae_ep):
        total_loss = 0
        for x, _ in trainloader:
            x = x.to(device)

            mu, logvar = encoder(x)
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            z = mu + eps * std

            x_hat = decoder(z)
            recon_loss = criterion(x_hat, x)
            kl_div = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())

            loss = recon_loss + kl_div

            enc_optim.zero_grad()
            dec_optim.zero_grad()
            loss.backward()
            enc_optim.step()
            dec_optim.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(trainloader)

        if epoch % 10 == 0:
            print(f'Epoch: {epoch} \t Loss: {avg_loss:.3f}')

    torch.save(encoder.state_dict(), os.path.join(enc_dec_dir, enc_model))
    torch.save(decoder.state_dict(), os.path.join(enc_dec_dir, dec_model))

    print("VAE Training Finished")

def distribution_save(Tr_x, Tr_y, vae_batch, encoder, enc_dec_dir, enc_model, device, distribution_dir, epsilon=1e-5):
    """
    VAE의 인코더를 사용하여 각 클래스별 다변량 정규 분포 (N_c = N(μ_c, Σ_c))를 생성 및 저장.
    - epsilon: 공분산 행렬 정칙화를 위한 작은 값 (default=1e-5)
    """
    trainset = Custom_data(Tr_x, Tr_y)
    trainloader = DataLoader(trainset, batch_size=vae_batch, shuffle=True)

    encoder.load_state_dict(torch.load(os.path.join(enc_dec_dir, enc_model)))
    encoder.eval()

    Z = [[] for _ in range(7)]  # 7개의 클래스에 대한 잠재 벡터 저장
    with torch.no_grad():
        for x, label in trainloader:
            x = x.to(device)
            mu, _ = encoder(x)  # 잠재 공간의 평균 벡터 추출
            for j in range(len(label)):
                Z[label[j]].append(mu[j].cpu())

    distribution = []
    for i in range(7):
        Z[i] = torch.stack(Z[i])        # 클래스 i에 해당하는 모든 샘플을 Tensor로 변환
        mean = torch.mean(Z[i], dim=0)  # 평균 벡터 μ_c 계산

        # 공분산 행렬 Σ_c 계산 및 정칙화
        cov = torch.Tensor(np.cov(Z[i].T.numpy()))
        cov += torch.eye(cov.shape[0]) * epsilon  # 정칙화 (대각 행렬에 작은 값 추가)

        # 다변량 정규 분포 생성
        distribution.append(mn.MultivariateNormal(mean, cov))

    # 분포 저장
    torch.save({'distribution': distribution}, os.path.join(distribution_dir, 'distribution.pt'))
    print(f'Saved latent space distribution')

def distritubtion_load(distribution_dir):
    """ 저장된 다변량 정규분포를 불러오는 함수 """
    saved_distribution_dir = os.path.join(distribution_dir, 'distribution.pt')

    if not os.path.exists(saved_distribution_dir):
        raise FileNotFoundError(f"{saved_distribution_dir} not found. 먼저 latent_space_distribution()을 실행하세요.")

    # 🔹 PyTorch 2.6 이후 `weights_only=False` 명시적으로 설정
    data = torch.load(saved_distribution_dir, weights_only=False)
    return data['distribution']

def conditional_latent_generator(device, num_classes, batch_size, distribution_dir, distribution=None):
    """
    저장된 다변량 정규분포에서 샘플링하여 Latent Vector 생성.
    """
    if distribution is None:
        distribution = distritubtion_load(distribution_dir)  # 저장된 분포 불러오기

    class_labels = torch.randint(0, num_classes, (batch_size,), dtype=torch.long).to(device)
    fake_z = torch.stack([distribution[c.item()].sample((1,)).squeeze(0) for c in class_labels])
    return fake_z.to(device), class_labels.to(device)

def initialize_gan(encoder, device, enc_dec_dir, enc_model, dec_model):
    """ VAE에서 학습된 가중치를 불러와 Generator(G)와 Discriminator(D)를 초기화 """

    # 🔹 Encoder 모델 로드
    encoder.load_state_dict(torch.load(os.path.join(enc_dec_dir, enc_model)))
    encoder.eval()  # 학습된 Encoder 사용

    # 🔹 Discriminator는 Encoder의 구조를 활용
    D = model.Discriminator(encoder).to(device)

    # 🔹 Generator는 VAE의 Decoder를 기반으로 생성
    G = model.Generator().to(device)
    G.load_state_dict(torch.load(os.path.join(enc_dec_dir, dec_model)), strict=False)

    return G, D
# ----------------------- Adversarial Training (GAN) -----------------------
def GAN_train(Tr_x, Tr_y, encoder, device, enc_dec_dir, enc_model, dec_model, gan_batch, gan_lr, gan_ep,
              distribution_dir, generator_model, num_classes=7):
    """ GAN 학습 수행 (클래스-조건부 잠재 벡터 생성기 활용) """
    trainset = Custom_data(Tr_x, Tr_y)
    trainloader = DataLoader(trainset, batch_size=gan_batch, shuffle=True)

    G, D = initialize_gan(encoder, device, enc_dec_dir, enc_model, dec_model)  # VAE에서 학습된 가중치 사용

    optimizerG = optim.Adam(G.parameters(), lr=gan_lr, betas=(0.5, 0.999))
    optimizerD = optim.Adam(D.parameters(), lr=gan_lr, betas=(0.5, 0.999))
    criterion = nn.CrossEntropyLoss()

    for epoch in range(gan_ep):
        total_loss_D = 0
        total_loss_G = 0

        for x, labels in trainloader:
            x = x.to(device)
            labels = labels.to(device)

            # ---------------------- (1) 판별기 학습 (Discriminator Training) ----------------------
            real_output = D(x)  # 실제 데이터 판별 결과
            loss_real = criterion(real_output, labels)  # 실제 데이터는 원래 클래스 레이블을 유지

            # 가짜 데이터 생성 (Class-Conditional Latent Vector 사용)
            batch_size = x.size(0)
            fake_z, fake_labels = conditional_latent_generator(device, num_classes, batch_size, distribution_dir,distribution=None)
            fake = G(fake_z)

            fake_output = D(fake.detach())  # 판별기에 가짜 데이터 입력
            loss_fake = criterion(fake_output, fake_labels)  # 가짜 데이터는 해당 클래스처럼 보이도록 학습

            loss_D = (loss_real + loss_fake) / 2  # 판별기 손실 함수 최적화
            optimizerD.zero_grad()
            loss_D.backward()
            optimizerD.step()
            total_loss_D += loss_D.item()

            # ---------------------- (2) 생성기 학습 (Generator Training) ----------------------
            fake_output = D(fake)  # 판별기에 생성된 이미지 입력
            loss_G = criterion(fake_output, fake_labels)  # 생성된 데이터가 해당 클래스처럼 보이도록 학습

            optimizerG.zero_grad()
            loss_G.backward()
            optimizerG.step()
            total_loss_G += loss_G.item()

        avg_loss_D = total_loss_D / len(trainloader)
        avg_loss_G = total_loss_G / len(trainloader)
        print(f'Epoch {epoch+1}/{gan_ep} - D Loss: {avg_loss_D:.4f} - G Loss: {avg_loss_G:.4f}')

    torch.save(G.state_dict(), os.path.join(enc_dec_dir, generator_model))
    print("BAGAN Training Finished")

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
