import collections
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset
import numpy as np
from sklearn.neighbors import NearestNeighbors
import time
import os
import model.structure.CNN as Cnn
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

print(torch.version.cuda)  # 10.1
t3 = time.time()
##############################################################################
"""args for AE"""

args = {}
args['dim_h'] = 64  # factor controlling size of hidden layers
args['n_channel'] = 1  # 3    # number of channels in the input data

args['n_z'] = 300  # 600     # number of dimensions in latent space.

args['sigma'] = 1.0  # variance in n_z
args['lambda'] = 0.01  # hyper param for weight of discriminator loss
args['lr'] = 0.0002  # learning rate for Adam optimizer .000
args['epochs'] = 200  # how many epochs to run for
args['batch_size'] = 64  # batch size for SGD
args['save'] = True  # save weights at each epoch of training if True
args['train'] = True  # train networks if True, else load networks from

args['dataset'] = 'mnist'  # 'fmnist' # specify which dataset to use


##############################################################################


## create encoder model and decoder model
class Encoder(nn.Module):
    def __init__(self, args):
        super(Encoder, self).__init__()

        self.n_channel = args['n_channel']
        self.dim_h = args['dim_h']
        self.n_z = args['n_z']

        # convolutional filters, work excellent with image data
        self.conv = nn.Sequential(
            nn.Conv2d(1, 64, 4, 2, 1, bias=False),
            # nn.ReLU(True),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(64, 64 * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(64 * 2),
            # nn.ReLU(True),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(64 * 2, 64* 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(64 * 4),
            # nn.ReLU(True),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(64 * 4, 64 * 8, 4, 2, 1, bias=False),
            # 3d and 32 by 32
            # nn.Conv2d(self.dim_h * 4, self.dim_h * 8, 4, 1, 0, bias=False),
            nn.BatchNorm2d(64 * 8),  # 40 X 8 = 320
            # nn.ReLU(True),
            nn.LeakyReLU(0.2, inplace=True))  # ,
        # nn.Conv2d(self.dim_h * 8, 1, 2, 1, 0, bias=False))
        # nn.Conv2d(self.dim_h * 8, 1, 4, 1, 0, bias=False))
        # final layer is fully connected

        self.fc = nn.Linear(64* (2 ** 3), 300)

    def forward(self, x):
        # print('enc')
        # print('input ',x.size()) #torch.Size([100, 3,32,32])
        x = self.conv(x)

        x = x.squeeze()
        # print('aft squeeze ',x.size()) #torch.Size([128, 320])
        # aft squeeze  torch.Size([100, 320])
        x = self.fc(x)
        # print('out ',x.size()) #torch.Size([128, 20])
        ### out  torch.Size([batch_size, 300])########
        return x

class Decoder(nn.Module):
    def __init__(self, args):
        super(Decoder, self).__init__()
        # first layer is fully connected
        self.fc = nn.Sequential(
            nn.Linear(300, 64 * 8 * 7 * 7),
            nn.ReLU())

        # deconvolutional filters, essentially inverse of convolutional filters
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(64 * 8, 64 * 4, 4),
            nn.BatchNorm2d(64 * 4),
            nn.ReLU(True),
            nn.ConvTranspose2d(64 * 4, 64 * 2, 4),
            nn.BatchNorm2d(64 * 2),
            nn.ReLU(True),
            nn.ConvTranspose2d(64 * 2, 1, 4, stride=2),
            # nn.Sigmoid())
            nn.Tanh())

    def forward(self, x):
        # print('dec')
        # print('input ',x.size())
        x = self.fc(x)
        x = x.view(-1, 64 * 8, 7, 7)
        x = self.deconv(x)
        return x


##############################################################################
"""set models, loss functions"""

# control which parameters are frozen / free for optimization
def free_params(module: nn.Module):
    for p in module.parameters():
        p.requires_grad = True

def frozen_params(module: nn.Module):
    for p in module.parameters():
        p.requires_grad = False


##############################################################################
"""functions to create SMOTE images"""

def biased_get_class(c):
    xbeg = dec_x[dec_y == c]
    ybeg = dec_y[dec_y == c]

    return xbeg, ybeg
    # return xclass, yclass

def G_SM(X, y, n_to_sample, cl):
    # determining the number of samples to generate
    # n_to_sample = 10

    # fitting the model
    n_neigh = 5 + 1
    nn = NearestNeighbors(n_neighbors=n_neigh, n_jobs=1)
    nn.fit(X)
    dist, ind = nn.kneighbors(X)

    # generating samples
    base_indices = np.random.choice(list(range(len(X))), n_to_sample)
    neighbor_indices = np.random.choice(list(range(1, n_neigh)), n_to_sample)

    X_base = X[base_indices]
    X_neighbor = X[ind[base_indices, neighbor_indices]]

    samples = X_base + np.multiply(np.random.rand(n_to_sample, 1),
                                   X_neighbor - X_base)

    # use 10 as label because 0 to 9 real classes and 1 fake/smoted = 10
    return samples, [cl] * n_to_sample

def Get_minor_class(train_x,train_y,c):
    x_class = train_x[train_y == c]  #x_class -> c랑 label이 같은 데이터에서 x 데이터 추출
    y_class = train_y[train_y == c]  #y_class -> c랑 label이 같은 데이터에서 y 데이터 추출

    return x_class, y_class
    # return xclass, yclass

# xsamp, ysamp = SM(xclass,yclass)

###############################################################################


# NOTE: Download the training ('.../0_trn_img.txt') and label files
# ('.../0_trn_lab.txt').  Place the files in directories (e.g., ../MNIST/trn_img/
# and /MNIST/trn_lab/).  Originally, when the code was written, it was for 5 fold
# cross validation and hence there were 5 files in each of the
# directories.  Here, for illustration, we use only 1 training and 1 label
# file (e.g., '.../0_trn_img.txt' and '.../0_trn_lab.txt').


dtrnimg = 'D:/practice/mnist/data/trn_img/'
dtrnlab = 'D:/practice/mnist/data/trn_lab/'

ids = os.listdir(dtrnimg)
idtri_f = [os.path.join(dtrnimg, image_id) for image_id in ids]
print(idtri_f)

ids = os.listdir(dtrnlab)
idtrl_f = [os.path.join(dtrnlab, image_id) for image_id in ids]
print(idtrl_f)

encoder = Encoder(args)
decoder = Decoder(args)

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(device)
decoder = decoder.to(device)
encoder = encoder.to(device)

train_on_gpu = torch.cuda.is_available()

# decoder loss function
criterion = nn.MSELoss()
criterion = criterion.to(device)

trnimgfile = idtri_f[0]
trnlabfile = idtrl_f[0]

print(trnimgfile)
print(trnlabfile)
dec_x = np.loadtxt(trnimgfile)
dec_y = np.loadtxt(trnlabfile)

'train 갯수(0~9) -> 4000,2000,1000,750,500,350,200,100,60,40 -> 총 9000개'
print('train imgs before reshape ', dec_x.shape)
print('train labels ', dec_y.shape)
print(collections.Counter(dec_y))
dec_x = dec_x.reshape(dec_x.shape[0], 1, 28, 28)
print('train imgs after reshape ', dec_x.shape)

batch_size = 64
num_workers = 0

# torch.Tensor returns float so if want long then use torch.tensor
tensor_x = torch.Tensor(dec_x)
tensor_y = torch.tensor(dec_y, dtype=torch.long)
mnist_bal = TensorDataset(tensor_x, tensor_y)
train_loader = torch.utils.data.DataLoader(mnist_bal,batch_size=batch_size, shuffle=True, num_workers=num_workers)

classes = ('0', '1', '2', '3', '4','5', '6', '7', '8', '9')

best_loss = np.inf

t0 = time.time()
if args['train']:
    enc_optim = torch.optim.Adam(encoder.parameters(), lr=args['lr'])
    dec_optim = torch.optim.Adam(decoder.parameters(), lr=args['lr'])

    for epoch in range(args['epochs']):
        train_loss = 0.0
        tmse_loss = 0.0
        tdiscr_loss = 0.0
        # train for one epoch -- set nets to train mode
        encoder.train()
        decoder.train()

        for images, labs in train_loader:
            # zero gradients for each batch
            encoder.zero_grad()
            decoder.zero_grad()
            # print(images)
            images, labs = images.to(device), labs.to(device)
            # print('images ',images.size())
            labsn = labs.detach().cpu().numpy() #labsn -> labs_numpy
            # print('labsn ',labsn.shape, labsn)

            # run images
            z_hat = encoder(images) #z_hat shape =(batch_size,latent_variable)

            x_hat = decoder(z_hat)  # decoder outputs tanh
            # print('xhat ', x_hat.size())
            # print(x_hat)
            mse = criterion(x_hat, images)
            # print('mse ',mse)

            resx = []
            resy = []

            tc = np.random.choice(10, 1) #1~9사이 랜덤
            # tc = 9

            xbeg = dec_x[dec_y == tc] #xbeg = 데이터에서 클래스 하나 선택
            ybeg = dec_y[dec_y == tc]

            xlen = len(xbeg)
            nsamp = min(xlen, 64) # 64 => batch_size

            ind = np.random.choice(list(range(len(xbeg))), nsamp, replace=False) # xbeg에서 배치사이즈 만큼(클래스의 인스턴스 갯수가 배치 사이즈보다 작으면
                                                                                 # 그 수만큼 랜덤 숫자 선택

            xclass = xbeg[ind] #xclass 데이터에서 선택한 하나의 클래스에서 배치사이즈만큼 랜덤으로 선택한 것
            yclass = ybeg[ind]

            xclen = len(xclass)
            # print('xclen ',xclen)
            xcminus = np.arange(1, xclen)
            # print('minus ',xcminus.shape,xcminus)

            xcplus = np.append(xcminus, 0)
            # print('xcplus ',xcplus)

            #xcnew = xclass를 한칸씩 민후 (배치 사이즈,채널, 넓이, 높이) 순으로 바꾼것
            xcnew = (xclass[[xcplus], :])
            # xcnew = np.squeeze(xcnew)
            xcnew = xcnew.reshape(xcnew.shape[1], xcnew.shape[2], xcnew.shape[3], xcnew.shape[4])
            # print('xcnew ',xcnew.shape)

            xcnew = torch.Tensor(xcnew)
            xcnew = xcnew.to(device)

            # encode xclass to feature space
            xclass = torch.Tensor(xclass)
            xclass = xclass.to(device)

            xclass = encoder(xclass)
            # print('xclass ',xclass.shape)

            xclass = xclass.detach().cpu().numpy()

            xc_enc = (xclass[[xcplus], :])
            xc_enc = np.squeeze(xc_enc)
            # print('xc enc ',xc_enc.shape)

            xc_enc = torch.Tensor(xc_enc)
            xc_enc = xc_enc.to(device)

            ximg = decoder(xc_enc)

            mse2 = criterion(ximg, xcnew)

            comb_loss = mse2 + mse
            comb_loss.backward()

            enc_optim.step()
            dec_optim.step()

            train_loss += comb_loss.item() * images.size(0)
            tmse_loss += mse.item() * images.size(0)
            tdiscr_loss += mse2.item() * images.size(0)

        # print avg training statistics
        train_loss = train_loss / len(train_loader)
        tmse_loss = tmse_loss / len(train_loader)
        tdiscr_loss = tdiscr_loss / len(train_loader)
        print('Epoch: {} \tTrain Loss: {:.6f} \tmse loss: {:.6f} \tmse2 loss: {:.6f}'.format(epoch,
                                                                                             train_loss, tmse_loss,
                                                                                             tdiscr_loss))

        # store the best encoder and decoder models
        # here, /crs5 is a reference to 5 way cross validation, but is not
        # necessary for illustration purposes
        if train_loss < best_loss:
            print('Saving..')
            path_enc = '.../MNIST/models/crs5/' \
                       + str(i) + '/bst_enc.pth'
            path_dec = '.../MNIST/models/crs5/' \
                       + str(i) + '/bst_dec.pth'

            torch.save(encoder.state_dict(), path_enc)
            torch.save(decoder.state_dict(), path_dec)

            best_loss = train_loss

    # in addition, store the final model (may not be the best) for
    # informational purposes
    path_enc = '.../MNIST/models/crs5/' \
               + str(i) + '/f_enc.pth'
    path_dec = '.../MNIST/models/crs5/' \
               + str(i) + '/f_dec.pth'
    print(path_enc)
    print(path_dec)
    torch.save(encoder.state_dict(), path_enc)
    torch.save(decoder.state_dict(), path_dec)
    print()

t1 = time.time()
print('total time(min): {:.2f}'.format((t1 - t0) / 60))

t4 = time.time()
print('final time(min): {:.2f}'.format((t4 - t3) / 60))
