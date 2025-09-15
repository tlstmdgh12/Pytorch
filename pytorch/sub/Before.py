##dcgan 수정전 5/12 오후 9시 46분
# nn.ConvTranspose2d(n_channels, out_channels, kernel_size, stride=1, padding=0, output_padding=0,) , padding = 1 -> 외곽을 0으로 한겹
class Generator(nn.Module):
    def __init__(self):
        super(Generator,self).__init__()
        self.n_features = 128
        self.conv = nn.Sequential(                                                       # input = 128* (1*1)
                nn.ConvTranspose2d(self.n_features,256,3,1, bias=False),nn.LeakyReLU(0.2), #원래 nn.Relu(true) /  이미지 사이즈 1->4 / output = 256 * (4*4)
                nn.ConvTranspose2d(256, 128, 3, 2, bias=False), nn.LeakyReLU(0.2),     # 이미지 사이즈 4->16 / output = 128 * (16*16)
                nn.ConvTranspose2d(128, 64, 3, 2, 0, 1, bias = False), nn.LeakyReLU(0.2),    # 이미지 사이즈 16->64 / output = 64 * (64*64)
                nn.ConvTranspose2d(64, 32, 5, 3, bias=False), nn.LeakyReLU(0.2),            # 이미지 사이즈 64->256 / output = 1 * (256*256)
                nn.ConvTranspose2d(32, 1, 9, 5, 0, 2, bias=False), nn.Tanh())

                 # nn.ConvTranspose2d(self.n_features, 256, 4, 4, bias=False),nn.ReLU(True),  # 이미지 사이즈 1->4 / output = 256 * (4*4)
                # nn.ConvTranspose2d(256, 128, 4, 4, bias=False), nn.ReLU(True),  # 이미지 사이즈 4->16 / output = 128 * (16*16)
                # nn.ConvTranspose2d(128, 64, 4, 4, bias=False), nn.ReLU(True),  # 이미지 사이즈 16->64 / output = 64 * (64*64)
                # nn.ConvTranspose2d(64, 1, 4, 4, bias=False), nn.Tanh())  # 이미지 사이즈 64->256 / output = 1 * (256*256)

#    ConvTraspose2d_outsize(1,3,1,0,0)
#    ConvTraspose2d_outsize(3, 3, 2, 0, 0)
    def forward(self, x):
        x=x.view(-1,self.n_features,1,1)
        x=self.conv(x)
        return x

# nn.Conv2d(in_channels, out_channels, 필터 사이즈, stride=1, padding=0,)
class Discriminator(nn.Module):     #256->64->4->1로 거꾸로 내려가기
    def __init__(self):
        super(Discriminator,self).__init__()
        self.conv = nn.Sequential(
                     nn.Conv2d(1, 128, 9,5,1, bias=False),
                     nn.LeakyReLU(0.2),
                     nn.Conv2d(128, 256, 4,3,1, bias=False),
                     nn.LeakyReLU(0.2),
                     nn.Conv2d(256, 256, 5,3,1, bias=False),
                     nn.LeakyReLU(0.2),
                     nn.Conv2d(256, 1, 4,2,0, bias=False),
                     nn.Sigmoid())
#                     nn.Conv2d(1,128,3,4,1, bias=False),
#                     nn.LeakyReLU(0.2),
#                     nn.Conv2d(128, 256, 3, 4, 1, bias=False),
#                     nn.LeakyReLU(0.2),
#                     nn.Conv2d(256, 256, 3, 4, 1, bias=False),
#                     nn.LeakyReLU(0.2, inplace=True),
#                     nn.Conv2d(256, 1, 3, 4, 1, bias=False),
#                     nn.Sigmoid())

    def forward(self, x):
        x=self.conv(x)
        return x.view(-1,1)