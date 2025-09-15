import os
from torch.utils.data import TensorDataset
import time
import torch
import torch.nn as nn
import torch.distributions.multivariate_normal as mn
import numpy as np
import pytorch.Methodology.DeepSMOTE.Simulator.utils as util
import math
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from torch import optim
from torchsummary import summary
from matplotlib import pyplot as plt
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
torch.cuda.empty_cache() #gpu 캐시 데이터 삭제 - gpu out-of-memory 해결

# OpenMP 오류 해결
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1"
torch.set_num_threads(1)

data_path = 'E:\\Bearing\\Data\\signal_data\\array\\normalization\\10240'
Tr_Te_ratio = 7
mj_num = 500
s_mi_num = 100
w_mi_num = 100
batch_size_ = 32
vae_ep = 3
vae_lr = 0.001
gan_ep = 3
gan_lr = 0.001
enc_dec_dir = 'C:\\Users\\신승호\\Desktop\\save_path\\model\\save\\BAGAN'      # enc, dec 상위 저장 폴더
distribution_dir = 'C:\\Users\\신승호\\Desktop\\save_path\\model\\save\\BAGAN'
enc_model = f'encoder.pth'
dec_model = f'decoder.pth'
latent_size = 128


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

class Encoder(nn.Module):
    def __init__(self):
        super(Encoder, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, (4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.3),
            nn.MaxPool2d(1, 2),

            nn.Conv2d(16, 32, (4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.3),
            nn.MaxPool2d(1, 2),

            nn.Conv2d(32, 64, (4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.3),
            nn.MaxPool2d(1, 2),

            nn.Conv2d(64, 128, (4, 1), stride=(2, 1), padding=(1, 0), bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.3),
            nn.MaxPool2d(1, 2),
        )

        self.fc_mu = nn.Linear(40 * 128, 128)
        self.fc_logvar = nn.Linear(40 * 128, 128)

    def forward(self, x):
        x = self.features(x)
        x = x.view(-1, 40 * 128)
        mu = self.fc_mu(x)
        logvar = self.fc_logvar(x)
        return mu, logvar
class Decoder(nn.Module):
    def __init__(self, latent_dim=128):
        super(Decoder, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(latent_dim, 128 * 40 * 1),
            nn.ReLU()
        )

        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(128, 64, (8, 1), stride=(4, 1), padding=(2, 0), bias=False),
            nn.ReLU(True),
            nn.Dropout(0.3),

            nn.ConvTranspose2d(64, 32, (8, 1), stride=(4, 1), padding=(2, 0), bias=False),
            nn.ReLU(True),
            nn.Dropout(0.3),

            nn.ConvTranspose2d(32, 16, (8, 1), stride=(4, 1), padding=(2, 0), bias=False),
            nn.ReLU(True),
            nn.Dropout(0.3),

            nn.ConvTranspose2d(16, 1, (8, 1), stride=(4, 1), padding=(2, 0), bias=False),
            nn.Tanh()
        )

    def forward(self, x):
        x = self.fc(x)
        x = x.view(-1, 128, 40, 1)
        x = self.deconv(x)
        return x

# ----------------------- VAE 학습 -----------------------
def train_vae(vae_lr, vae_ep, train_loader, enc_dec_dir, enc_model, dec_model):
    encoder = Encoder().to(device)
    decoder = Decoder().to(device)
    criterion = nn.MSELoss()
    enc_optim = torch.optim.Adam(encoder.parameters(), lr=vae_lr)
    dec_optim = torch.optim.Adam(decoder.parameters(), lr=vae_lr)

    encoder.train()
    decoder.train()

    for epoch in range(vae_ep):
        total_loss = 0
        for x, _ in train_loader:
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

        avg_loss = total_loss / len(train_loader)

        if epoch % 10 == 0:
            print(f'Epoch: {epoch} \t Loss: {avg_loss:.3f}')

    torch.save(encoder.state_dict(), os.path.join(enc_dec_dir, enc_model))
    torch.save(decoder.state_dict(), os.path.join(enc_dec_dir, dec_model))

    print("VAE Training Finished")

# ----------------------- 다변량 정규 분포 학습 -----------------------
def train_distribution(enc_dec_dir, enc_model, train_loader, distribution_dir, epsilon=1e-5):
    """
    VAE의 인코더를 사용하여 각 클래스별 다변량 정규 분포 (N_c = N(μ_c, Σ_c))를 생성 및 저장.
    - epsilon: 공분산 행렬 정칙화를 위한 작은 값 (default=1e-5)
    """
    encoder = Encoder().to(device)
    encoder.load_state_dict(torch.load(os.path.join(enc_dec_dir, enc_model)))
    encoder.eval()

    Z = [[] for _ in range(7)]  # 7개의 클래스에 대한 잠재 벡터 저장
    with torch.no_grad():
        for x, label in train_loader:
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
def load_distribution(distribution_dir):
    """ 저장된 다변량 정규분포를 불러오는 함수 """
    saved_distribution_dir = os.path.join(distribution_dir, 'distribution.pt')

    if not os.path.exists(saved_distribution_dir):
        raise FileNotFoundError(f"{saved_distribution_dir} not found. 먼저 latent_space_distribution()을 실행하세요.")

    # 🔹 PyTorch 2.6 이후 `weights_only=False` 명시적으로 설정
    data = torch.load(saved_distribution_dir, weights_only=False)
    return data['distribution']
def conditional_latent_generator(num_classes, batch_size, distribution_dir, distribution=None):
    """
    저장된 다변량 정규분포에서 샘플링하여 Latent Vector 생성.
    """
    if distribution is None:
        distribution = load_distribution(distribution_dir)  # 저장된 분포 불러오기

    class_labels = torch.randint(0, num_classes, (batch_size,), dtype=torch.long).to(device)
    fake_z = torch.stack([distribution[c.item()].sample((1,)).squeeze(0) for c in class_labels])
    return fake_z.to(device), class_labels.to(device)

# ----------------------- GAN 학습 -----------------------
class Generator(nn.Module):
    def __init__(self, latent_dim=128):
        super(Generator, self).__init__()
        self.model = Decoder(latent_dim)  # VAE의 Decoder를 그대로 사용

    def forward(self, x):
        return self.model(x)
class Discriminator(nn.Module):
    def __init__(self, encoder, num_classes=7):
        """
        Encoder의 구조를 그대로 가져와서 Discriminator를 생성
        """
        super(Discriminator, self).__init__()

        # 🔹 Encoder의 합성곱 계층을 그대로 사용
        self.features = encoder.features  # CNN 기반 특징 추출 레이어 공유

        # 🔹 Fully Connected Layer (판별을 위한 FC 레이어 추가)
        self.fc = nn.Sequential(
            nn.Linear(40 * 128, 128),  # Encoder 출력 크기를 그대로 사용
            nn.LeakyReLU(0.2),
            nn.Linear(128, num_classes + 1),  # Fake Class 포함
            nn.Softmax(dim=1)  # 확률 분포 반환
        )

    def forward(self, x):
        x = self.features(x)  # 🔹 CNN을 통해 특징 추출
        x = x.view(x.size(0), -1)  # 🔹 Flatten (배치 크기, 40*128)
        x = self.fc(x)  # 🔹 FC 레이어 통과
        return x


def initialize_gan(enc_dec_dir, enc_model, dec_model):
    """ VAE에서 학습된 가중치를 불러와 Generator(G)와 Discriminator(D)를 초기화 """
    # 🔹 Encoder 모델 로드
    encoder = Encoder().to(device)
    encoder.load_state_dict(torch.load(os.path.join(enc_dec_dir, enc_model)))
    encoder.eval()  # 학습된 Encoder 사용

    # 🔹 Discriminator는 Encoder의 구조를 활용
    D = Discriminator(encoder).to(device)

    # 🔹 Generator는 VAE의 Decoder를 기반으로 생성
    G = Generator().to(device)
    G.load_state_dict(torch.load(os.path.join(enc_dec_dir, dec_model)), strict=False)

    return G, D
# ----------------------- Adversarial Training (GAN) -----------------------
def train_gan(gan_ep, train_loader, gan_lr, enc_dec_dir, enc_model, dec_model, distribution_dir, num_classes=7):
    """ GAN 학습 수행 (클래스-조건부 잠재 벡터 생성기 활용) """
    G, D = initialize_gan(enc_dec_dir, enc_model, dec_model)  # VAE에서 학습된 가중치 사용

    optimizerG = optim.Adam(G.parameters(), lr=gan_lr, betas=(0.5, 0.999))
    optimizerD = optim.Adam(D.parameters(), lr=gan_lr, betas=(0.5, 0.999))
    criterion = nn.CrossEntropyLoss()

    # 저장된 다변량 정규분포 불러오기
    # distribution = load_distribution(distribution_dir)

    for epoch in range(gan_ep):
        total_loss_D = 0
        total_loss_G = 0

        for x, labels in train_loader:
            x = x.to(device)
            labels = labels.to(device)

            # ---------------------- (1) 판별기 학습 (Discriminator Training) ----------------------
            real_output = D(x)  # 실제 데이터 판별 결과
            loss_real = criterion(real_output, labels)  # 실제 데이터는 원래 클래스 레이블을 유지

            # 가짜 데이터 생성 (Class-Conditional Latent Vector 사용)
            batch_size = x.size(0)
            fake_z, fake_labels = conditional_latent_generator(num_classes, batch_size, distribution_dir)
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

        avg_loss_D = total_loss_D / len(train_loader)
        avg_loss_G = total_loss_G / len(train_loader)
        print(f'Epoch {epoch+1}/{gan_ep} - D Loss: {avg_loss_D:.4f} - G Loss: {avg_loss_G:.4f}')

    torch.save(G.state_dict(), os.path.join(enc_dec_dir, "bagan_generator.pth"))
    print("BAGAN Training Finished")

def oversampling(distribution_dir, enc_dec_dir, generator_model, generated_num, class_range=[1, 2, 3, 4, 5, 6]):
    """
    특정 클래스 (1~6) 각각 50개씩 생성 후 NumPy 배열로 반환.
    - distribution_dir: 저장된 다변량 정규분포 파일 위치
    - generator_path: 학습된 Generator 모델 경로
    - class_range: 생성할 클래스 범위 (디폴트: 1~6)
    - samples_per_class: 각 클래스당 생성할 샘플 개수 (디폴트: 50)

    Returns:
        - sum_x: 생성된 데이터 (NumPy 배열, shape: (총 샘플 개수, feature_dim))
        - sum_y: 레이블 (NumPy 배열, shape: (총 샘플 개수,))
    """
    # ✅ 저장된 다변량 정규분포 불러오기
    distribution = load_distribution(distribution_dir)

    # ✅ 학습된 Generator 로드
    G = Generator().to(device)
    generator_path = os.path.join(enc_dec_dir, generator_model)
    G.load_state_dict(torch.load(generator_path))
    G.eval()

    all_x, all_y = [], []

    for class_label in class_range:
        # ✅ 특정 클래스만 샘플링
        fake_z = torch.stack([distribution[class_label].sample((1,)).squeeze(0) for _ in range(generated_num)])

        with torch.no_grad():
            generated_data = G(fake_z).cpu().numpy()

        # ✅ 리스트에 추가
        all_x.append(generated_data)
        all_y.append(np.full((generated_num,), class_label))  # 같은 클래스 레이블로 채움

    # ✅ NumPy 배열로 변환 및 합치기
    sum_x = np.vstack(all_x)  # (총 샘플 개수, feature_dim)
    sum_x = sum_x.reshape(sum_x.shape[0],-1)
    sum_y = np.concatenate(all_y)  # (총 샘플 개수,)

    return sum_x, sum_y

'########RUN################################'
Tr_x, Tr_y, Te_x, Te_y = util.Data_sampling(Tr_Te_ratio, data_path, mj_num,
                                            s_mi_num, w_mi_num)
trainset = Custom_data(Tr_x, Tr_y)
trainloader = DataLoader(trainset, batch_size=batch_size_, shuffle=True)

train_vae(vae_lr, vae_ep, trainloader, enc_dec_dir, enc_model, dec_model)
train_distribution(enc_dec_dir, enc_model, trainloader, distribution_dir)
train_gan(gan_ep, trainloader, gan_lr, enc_dec_dir, enc_model, dec_model, distribution_dir)


# ✅ 모델 및 데이터 경로
generator_path = os.path.join(distribution_dir, "bagan_generator.pth")
generated_num = 50
# ✅ 클래스 2~7번만 생성하여 저장
x,y = oversampling(distribution_dir, generator_path, generated_num, class_range=[1, 2, 3, 4, 5, 6])

print('Rx')