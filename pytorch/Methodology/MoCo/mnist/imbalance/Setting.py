import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import Dataset,DataLoader,random_split
from torchvision.transforms import ToTensor, ToPILImage
from sklearn.manifold import TSNE
import pandas as pd
from PIL import Image
import numpy as np
import copy
import tqdm
import warnings
import time
import MoCo.MoCo_mnist.models as models
import MoCo.MoCo_mnist.imbalance.Main_moco_mnist as imbal
import model.structure.DeepSMOTE as Deep
import model.structure.CNN as Cnn
import MoCo.models as model
import matplotlib.pyplot as plt
torch.cuda.empty_cache() #gpu 캐시 데이터 삭제 - gpu out-of-memory 해결
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
warnings.filterwarnings(action='ignore') #userwarning 감추기


class MoCo_mnist:
    def __init__(self,exper_num_, mj_class, imbal_ratio, K,
                 moco_batch, moco_epochs, moco_lr,
                 lincls_epochs,csv_name):

        self.exper_num_ = exper_num_                       # exper_num_ = 전체 실험 횟수
        self.classes = { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9 }
        self.imbal_ratio = imbal_ratio
        self.mj_class = mj_class
        # self.te_mj_num = int((tr_mj_num)*3/10)
        self.te_mj_num = 892
        self.K = K                                         # K = queue(dictionary) size
        self.moco_batch = moco_batch
        self.moco_epochs = moco_epochs
        self.moco_lr = moco_lr
        self.model_path = 'D:\\MoCo\\mnist\\model'          # model 상위 경로 / model은 한 폴더 전부 저장
        self.plt_dir = 'D:\\MoCo\\mnist\\plot'             # plot 상위 경로
        self.lincls_epochs = lincls_epochs
        self.csv_name = csv_name


    def Run(self,exper_name,fig_name):

        Perform_Result = []
        Confusion_Result = []

        transform = imbal.DuplicatedCompose([
            transforms.RandomRotation(20),
            transforms.RandomResizedCrop(28, scale=(0.9, 1.1), ratio=(0.9, 1.1), interpolation=2),
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))])
        train_mnist = datasets.MNIST('./', train=True, download=True, transform=transform)

        test_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))])
        test_mnist = datasets.MNIST('./', train=False, download=True, transform=transform)

        for exper_num in range(self.exper_num_):

            self.fig = f'{fig_name}_{exper_num + 1}.png'  # figure name

            print(f'{exper_num + 1}번째 {exper_name} 실험 진행중입니다 ==============================================================')

            exper_start_time = time.time()

            '# Moco train'
            # Imbal로 만듬
            Query,Key,moco_x,moco_y,Tr_x,Tr_y = imbal.Generate_imbal(train_mnist, self.classes, self.mj_class, self.imbal_ratio)

            Moco_trainset = imbal.MoCo_Mnist_Custom_Data(Query,Key,moco_y)
            Moco_Train_loader = DataLoader(Moco_trainset, batch_size=self.moco_batch, shuffle=True)

            model_q = models.Encoder().to(device)
            model_k = copy.deepcopy(model_q)  # model_q 복사
            optimizer = optim.Adam(model_q.parameters(), lr=self.moco_lr, weight_decay=0.0001)  # weight_decay = overfitting 방지
            queue = imbal.initialize_queue(model_k, device, Moco_Train_loader, self.K)

            for epoch in range(1, self.moco_epochs + 1):

                imbal.train(model_q, model_k, device, Moco_Train_loader, queue,optimizer, epoch, self.K)

            torch.save(model_q.state_dict(), os.path.join(self.model_path, 'Imbal_model.pth'))


            '# Latent plot'
            # path = os.path.join(self.model_path,'Imbal_model.pth') # path = 모델 상위 폴더 + 하위 폴더 + 모델
            # model_q.load_state_dict(torch.load(path, map_location=torch.device('cpu')))  # gpu에서 저장한 모델을 cpu에서 불러오기
            #
            # data = []
            # targets = []
            #
            # for m in tqdm.tqdm(test_mnist):
            #     target = m[1]
            #     targets.append(target)
            #     x = m[0][0]
            #     x = x.view(1, *x.shape)
            #     x = x.to(device)
            #     feat = model_q(x)
            #     # data.append(feat.data.numpy()[0])
            #     data.append(feat.detach().cpu().numpy()[0])
            #
            # ret = TSNE(n_components=2, random_state=0).fit_transform(data)
            #
            # plt.ioff()
            #
            # imbal.show(test_mnist, targets, ret)
            #
            # plt_path = os.path.join(self.plt_dir, self.fig)
            #
            # plt.savefig(plt_path)
            # plt.close()

            '# Oversampling'
            G_x1, Gy_1 = imbal.Latent_Oversamp(model_q,moco_x,moco_y,'Imbal_model.pth',3100,5)
            G_x2, Gy_2 = imbal.Latent_Oversamp(model_q,moco_x,moco_y,'Imbal_model.pth',2700,5)

            G_x, G_y = np.concatenate((G_x1,G_x2)), np.concatenate((Gy_1,Gy_2))

            '# Tr_x, Te_x의 latent z 구하기'
            Tr_z = imbal.Latent_tr(Tr_x, model_q,'Imbal_model.pth')

            # Test set
            Te_x,Te_y = imbal.Generate_imbal_testset(test_mnist, self.classes, self.mj_class, self.imbal_ratio)
            Te_z = imbal.Latent_te(Te_x,model_q,'Imbal_model.pth')

            Sum_tr_z, Sum_tr_y = np.concatenate((Tr_z,G_x)), np.concatenate((Tr_y,G_y))

            '# Classification perform check'
            Trainset = Cnn.Custom_data(Sum_tr_z, Sum_tr_y)
            Train_loader = DataLoader(Trainset, batch_size=64, shuffle=True)

            Testset = Cnn.Custom_data(Te_z, Te_y)
            Test_loader = DataLoader(Testset, batch_size=32, shuffle=True)  # 기존 batch 32

            # Lincls(분류모델) 불러오기
            lincls = model.Mnist_Latent_lincls().to(device)

            # CNN Train ~ eval 까지 한번에
            confusion, precision, recall, f1 = Cnn.train_eval(Train_loader, Test_loader, lincls, 0.0005, self.lincls_epochs)

            perform = [precision, recall, f1]

            Perform_Result.append(perform)
            Confusion_Result.append(confusion)
            total_end_time = time.time() - exper_start_time
            print('1회 실험 소요된 시간 ... : {:.2f}'.format(total_end_time))

        pre_recall_f1_path = os.path.join('D:\\MoCo\\mnist\\perform\\pre_recall_f1',self.csv_name)
        confusion_path = os.path.join('D:\\MoCo\\mnist\\perform\\confusion', self.csv_name)

        Perform_Result = np.array(Perform_Result)
        df_1 = pd.DataFrame(Perform_Result)
        df_1.to_csv(pre_recall_f1_path, index=False, header=False)

        # confusion matrix 저장
        Confusion_Result = np.array(Confusion_Result)
        Confusion_Result = Confusion_Result.reshape((-1, 10))
        df_2 = pd.DataFrame(Confusion_Result)
        df_2.to_csv(confusion_path, index=False, header=False)

'# moco train에 mj+mi 사용'
class MoCo_mnist_2:
    def __init__(self,exper_num_, mj_class, imbal_ratio, K,
                 moco_batch, moco_epochs, moco_lr,
                 lincls_epochs,csv_name):

        self.exper_num_ = exper_num_                       # exper_num_ = 전체 실험 횟수
        self.classes = { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9 }
        self.imbal_ratio = imbal_ratio
        self.mj_class = mj_class
        # self.te_mj_num = int((tr_mj_num)*3/10)
        self.te_mj_num = 892
        self.K = K                                         # K = queue(dictionary) size
        self.moco_batch = moco_batch
        self.moco_epochs = moco_epochs
        self.moco_lr = moco_lr
        self.model_path = 'D:\\MoCo\\mnist\\model'          # model 상위 경로 / model은 한 폴더 전부 저장
        self.plt_dir = 'D:\\MoCo\\mnist\\plot'             # plot 상위 경로
        self.lincls_epochs = lincls_epochs
        self.csv_name = csv_name


    def Run(self,exper_name,fig_name):

        Perform_Result = []
        Confusion_Result = []

        transform = imbal.DuplicatedCompose([
            transforms.RandomRotation(20),
            transforms.RandomResizedCrop(28, scale=(0.9, 1.1), ratio=(0.9, 1.1), interpolation=2),
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))])
        train_mnist = datasets.MNIST('./', train=True, download=True, transform=transform)

        test_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))])
        test_mnist = datasets.MNIST('./', train=False, download=True, transform=transform)

        for exper_num in range(self.exper_num_):

            self.fig = f'{fig_name}_{exper_num + 1}.png'  # figure name

            print(f'{exper_num + 1}번째 {exper_name} 실험 진행중입니다 ==============================================================')

            exper_start_time = time.time()

            '# Moco train'
            # Imbal로 만듬
            Query,Key,Tr_x,Tr_y = imbal.Generate_imbal(train_mnist, self.classes, self.mj_class, self.imbal_ratio)

            Moco_trainset = imbal.MoCo_Mnist_Custom_Data(Query,Key,Tr_y)
            Moco_Train_loader = DataLoader(Moco_trainset, batch_size=self.moco_batch, shuffle=True)

            model_q = models.Encoder().to(device)
            model_k = copy.deepcopy(model_q)  # model_q 복사
            optimizer = optim.Adam(model_q.parameters(), lr=self.moco_lr, weight_decay=0.0001)  # weight_decay = overfitting 방지
            queue = imbal.initialize_queue(model_k, device, Moco_Train_loader, self.K)

            for epoch in range(1, self.moco_epochs + 1):

                imbal.train(model_q, model_k, device, Moco_Train_loader, queue,optimizer, epoch, self.K)

            torch.save(model_q.state_dict(), os.path.join(self.model_path, 'Imbal_model.pth'))


            '# Latent plot'
            # path = os.path.join(self.model_path,'Imbal_model.pth') # path = 모델 상위 폴더 + 하위 폴더 + 모델
            # model_q.load_state_dict(torch.load(path, map_location=torch.device('cpu')))  # gpu에서 저장한 모델을 cpu에서 불러오기
            #
            # data = []
            # targets = []
            #
            # for m in tqdm.tqdm(test_mnist):
            #     target = m[1]
            #     targets.append(target)
            #     x = m[0][0]
            #     x = x.view(1, *x.shape)
            #     x = x.to(device)
            #     feat = model_q(x)
            #     # data.append(feat.data.numpy()[0])
            #     data.append(feat.detach().cpu().numpy()[0])
            #
            # ret = TSNE(n_components=2, random_state=0).fit_transform(data)
            #
            # plt.ioff()
            #
            # imbal.show(test_mnist, targets, ret)
            #
            # plt_path = os.path.join(self.plt_dir, self.fig)
            #
            # plt.savefig(plt_path)
            # plt.close()

            '# Oversampling'
            G_x1, Gy_1 = imbal.Latent_Oversamp(model_q,Tr_x,Tr_y,'Imbal_model.pth',3100,5)
            G_x2, Gy_2 = imbal.Latent_Oversamp(model_q,Tr_x,Tr_y,'Imbal_model.pth',2700,5)

            G_x, G_y = np.concatenate((G_x1,G_x2)), np.concatenate((Gy_1,Gy_2))

            '# Tr_x, Te_x의 latent z 구하기'
            Tr_z = imbal.Latent_tr(Tr_x, model_q,'Imbal_model.pth')

            # Test set
            Te_x,Te_y = imbal.Generate_imbal_testset(test_mnist, self.classes, self.mj_class, self.imbal_ratio)
            Te_z = imbal.Latent_te(Te_x,model_q,'Imbal_model.pth')

            Sum_tr_z, Sum_tr_y = np.concatenate((Tr_z,G_x)), np.concatenate((Tr_y,G_y))

            '# Classification perform check'
            Trainset = Cnn.Custom_data(Sum_tr_z, Sum_tr_y)
            Train_loader = DataLoader(Trainset, batch_size=64, shuffle=True)

            Testset = Cnn.Custom_data(Te_z, Te_y)
            Test_loader = DataLoader(Testset, batch_size=32, shuffle=True)  # 기존 batch 32

            # Lincls(분류모델) 불러오기
            lincls = model.Mnist_Latent_lincls_2().to(device)

            # CNN Train ~ eval 까지 한번에
            confusion, precision, recall, f1 = Cnn.train_eval(Train_loader, Test_loader, lincls, 0.001, self.lincls_epochs)

            perform = [precision, recall, f1]

            Perform_Result.append(perform)
            Confusion_Result.append(confusion)
            total_end_time = time.time() - exper_start_time
            print('1회 실험 소요된 시간 ... : {:.2f}'.format(total_end_time))

        pre_recall_f1_path = os.path.join('D:\\MoCo\\mnist\\perform\\pre_recall_f1',self.csv_name)
        confusion_path = os.path.join('D:\\MoCo\\mnist\\perform\\confusion', self.csv_name)

        Perform_Result = np.array(Perform_Result)
        df_1 = pd.DataFrame(Perform_Result)
        df_1.to_csv(pre_recall_f1_path, index=False, header=False)

        # confusion matrix 저장
        Confusion_Result = np.array(Confusion_Result)
        Confusion_Result = Confusion_Result.reshape((-1, 10))
        df_2 = pd.DataFrame(Confusion_Result)
        df_2.to_csv(confusion_path, index=False, header=False)

class MoCo_mnist_bal:
    def __init__(self,exper_num_, mj_class, tr_mj_num, imbal_ratio, K,
                 moco_batch, moco_epochs, moco_lr,
                 lincls_epochs,csv_name):

        self.exper_num_ = exper_num_                       # exper_num_ = 전체 실험 횟수
        self.classes = { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9 }
        self.mj_class = mj_class                           # mj class 선택
        self.tr_mj_num = tr_mj_num
        self.imbal_ratio = imbal_ratio
        # self.te_mj_num = int((tr_mj_num)*3/10)
        self.te_num = 892
        self.K = K                                         # K = queue(dictionary) size
        self.moco_batch = moco_batch
        self.moco_epochs = moco_epochs
        self.moco_lr = moco_lr
        self.model_path = 'D:\\MoCo\\mnist\\model'          # model 상위 경로 / model은 한 폴더 전부 저장
        self.plt_dir = 'D:\\MoCo\\mnist\\plot'             # plot 상위 경로
        self.lincls_epochs = lincls_epochs
        self.csv_name = csv_name


    def Run(self,exper_name,fig_name):

        Perform_Result = []
        Confusion_Result = []

        transform = imbal.DuplicatedCompose([
            transforms.RandomRotation(20),
            transforms.RandomResizedCrop(28, scale=(0.9, 1.1), ratio=(0.9, 1.1), interpolation=2),
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))])
        train_mnist = datasets.MNIST('./', train=True, download=True, transform=transform)

        test_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))])
        test_mnist = datasets.MNIST('./', train=False, download=True, transform=transform)

        for exper_num in range(self.exper_num_):

            self.fig = f'{fig_name}_{exper_num + 1}.png'  # figure name

            print(f'{exper_num + 1}번째 {exper_name} 실험 진행중입니다 ==============================================================')

            exper_start_time = time.time()

            '# Moco train'
            # Imbal로 만듬
            moco_x,Query,Key,moco_y,Tr_x,Tr_y = imbal.Generate_imbal(train_mnist, self.classes, self.mj_class, self.imbal_ratio)

            Moco_trainset = imbal.MoCo_Mnist_Custom_Data(Query,Key,moco_y)
            Moco_Train_loader = DataLoader(Moco_trainset, batch_size=self.moco_batch, shuffle=True)

            model_q = models.Encoder_3().to(device)
            model_k = copy.deepcopy(model_q)  # model_q 복사
            optimizer = optim.Adam(model_q.parameters(), lr=self.moco_lr, weight_decay=0.0001)  # weight_decay = overfitting 방지
            queue = imbal.initialize_queue(model_k, device, Moco_Train_loader, self.K)

            for epoch in range(1, self.moco_epochs + 1):

                imbal.train(model_q, model_k, device, Moco_Train_loader, queue,optimizer, epoch, self.K)

            torch.save(model_q.state_dict(), os.path.join(self.model_path, 'Imbal_model.pth'))

            '# Latent plot'
            # path = os.path.join(self.model_path,'Imbal_model.pth') # path = 모델 상위 폴더 + 하위 폴더 + 모델
            # model_q.load_state_dict(torch.load(path, map_location=torch.device('cpu')))  # gpu에서 저장한 모델을 cpu에서 불러오기
            #
            # data = []
            # targets = []
            #
            # for m in tqdm.tqdm(test_mnist):
            #     target = m[1]
            #     targets.append(target)
            #     x = m[0][0]
            #     x = x.view(1, *x.shape)
            #     x = x.to(device)
            #     feat = model_q(x)
            #     # data.append(feat.data.numpy()[0])
            #     data.append(feat.detach().cpu().numpy()[0])
            #
            # ret = TSNE(n_components=2, random_state=0).fit_transform(data)
            #
            # plt.ioff()
            #
            # imbal.show(test_mnist, targets, ret)
            #
            # plt_path = os.path.join(self.plt_dir, self.fig)
            #
            # plt.savefig(plt_path)
            # plt.close()

            '# Oversampling'
            G_x1, Gy_1 = imbal.Latent_Oversamp(model_q,moco_x,moco_y,'Imbal_model.pth',2500,5)
            G_x2, Gy_2 = imbal.Latent_Oversamp(model_q,moco_x,moco_y,'Imbal_model.pth',2400,5)

            G_x, G_y = np.concatenate((G_x1,G_x2)), np.concatenate((Gy_1,Gy_2))

            '# Tr_x, Te_x의 latent z 구하기'
            Tr_z = imbal.Latent_tr(Tr_x, model_q,'Imbal_model.pth')

            # Test set
            Te_x,Te_y = imbal.Generate_imbal_testset_bal(test_mnist, self.classes, self.mj_class,self.te_mj_num,self.te_num)
            Te_z = imbal.Latent_te(Te_x,model_q,'Imbal_model.pth')

            Sum_tr_z, Sum_tr_y = np.concatenate((Tr_z,G_x)), np.concatenate((Tr_y,G_y))

            '# Classification perform check'
            Trainset = Cnn.Custom_data(Sum_tr_z, Sum_tr_y)
            Train_loader = DataLoader(Trainset, batch_size=64, shuffle=True)

            Testset = Cnn.Custom_data(Te_z, Te_y)
            Test_loader = DataLoader(Testset, batch_size=32, shuffle=True)  # 기존 batch 32

            # Lincls(분류모델) 불러오기
            lincls = model.Mnist_Latent_lincls().to(device)

            # CNN Train ~ eval 까지 한번에
            confusion, precision, recall, f1 = Cnn.train_eval(Train_loader, Test_loader, lincls, 1e-4, self.lincls_epochs)

            perform = [precision, recall, f1]

            Perform_Result.append(perform)
            Confusion_Result.append(confusion)
            total_end_time = time.time() - exper_start_time
            print('1회 실험 소요된 시간 ... : {:.2f}'.format(total_end_time))

        pre_recall_f1_path = os.path.join('D:\\MoCo\\mnist\\perform\\pre_recall_f1',
                                          self.csv_name)
        confusion_path = os.path.join('D:\\MoCo\\mnist\\perform\\confusion',
                                      self.csv_name)

        Perform_Result = np.array(Perform_Result)
        df_1 = pd.DataFrame(Perform_Result)
        df_1.to_csv(pre_recall_f1_path, index=False, header=False)

        # confusion matrix 저장
        Confusion_Result = np.array(Confusion_Result)
        Confusion_Result = Confusion_Result.reshape((-1, 10))
        df_2 = pd.DataFrame(Confusion_Result)
        df_2.to_csv(confusion_path, index=False, header=False)












