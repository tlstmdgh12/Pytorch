import os
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models.resnet import resnet50
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
from thop import profile, clever_format
from PIL import Image
from torchvision import transforms
from torchvision.datasets import CIFAR10
from torchsummary import summary

feature_dum = 128
temperature = 0.5
k = 200
batch = 64
ep = 500


'# Model'
class Model(nn.Module):
    def __init__(self, feature_dim=128):
        super(Model, self).__init__()

        self.f = []
        for name, module in resnet50().named_children():
            if name == 'conv1':
                module = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
            if not isinstance(module, nn.Linear) and not isinstance(module, nn.MaxPool2d):
                self.f.append(module)
        # encoder
        self.f = nn.Sequential(*self.f)
        # projection head
        self.g = nn.Sequential(nn.Linear(2048, 512, bias=False), nn.BatchNorm1d(512),
                               nn.ReLU(inplace=True), nn.Linear(512, feature_dim, bias=True))

    def forward(self, x):
        x = self.f(x)
        feature = torch.flatten(x, start_dim=1)
        out = self.g(feature)
        return F.normalize(feature, dim=-1), F.normalize(out, dim=-1)

'# Data prepare'
class CIFAR10Pair(CIFAR10):
    """CIFAR10 Dataset.
    """

    def __getitem__(self, index):
        img, target = self.data[index], self.targets[index]
        img = Image.fromarray(img)

        if self.transform is not None:
            pos_1 = self.transform(img)
            pos_2 = self.transform(img)

        if self.target_transform is not None:
            target = self.target_transform(target)

        return pos_1, pos_2, target

# train_transform에서 trainset augmentation 수행
train_transform = transforms.Compose([
    transforms.RandomResizedCrop(32),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomApply([transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8),
    transforms.RandomGrayscale(p=0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.4914, 0.4822, 0.4465], [0.2023, 0.1994, 0.2010])])
test_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.4914, 0.4822, 0.4465], [0.2023, 0.1994, 0.2010])])

train_data = CIFAR10Pair(root='data', train=True, transform=train_transform, download=True)
train_loader = DataLoader(train_data, batch_size=batch, shuffle=True, pin_memory=True, drop_last=True)

memory_data = CIFAR10Pair(root='data', train=True, transform=test_transform, download=True)
memory_loader = DataLoader(memory_data, batch_size=batch, shuffle=False, pin_memory=True)

test_data = CIFAR10Pair(root='data', train=False, transform=test_transform, download=True)
test_loader = DataLoader(test_data, batch_size=batch, shuffle=False, pin_memory=True)


#model setup and optimizer config
model = Model(feature_dum).cuda()
print(model)
summary(model,(3,32,32))

flops, params = profile(model, inputs=(torch.randn(1, 3, 32, 32).cuda(),))
flops, params = clever_format([flops, params])
print('# Model Params: {} FLOPs: {}'.format(params, flops))

optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-6)
c = len(memory_data.classes)

# training roop
results = {'train_loss': [], 'test_acc@1': [], 'test_acc@5': []}
save_name_pre = f'{feature_dum}_{temperature}_{k}_{batch}_{ep}'
if not os.path.exists('results'):
    os.mkdir(('results'))

best_acc = 0.0
for epoch in range(1, ep + 1):
    train_loss = train(model, train_loader, optimizer)
    results['train_loss'].append(train_loss)
    test_acc_1, test_acc_5 = test(model, memory_loader, test_loader)
    results['test_acc@1'].append(test_acc_1)
    results['test_acc@5'].append(test_acc_5)

    #save statistics
    data_frame = pd.DataFrame(data=results, index=range(1, epoch + 1))
    data_frame.to_csv('results/{}_statistics.csv'.format(save_name_pre), index_label='epoch')
    if test_acc_1 > best_acc:
        best_acc = test_acc_1
        torch.save(model.state_dict(), 'results/{}_model.pth'.format(save_name_pre))




'#train'
model.train()
total_loss, totla_num, train_bar = 0.0, 0, tqdm(train_loader)

for pos_1, pos_2, target in train_bar:
    pos_1, pos_2 = pos_1.cuda(non_blocking=True), pos_2.cuda(non_blocking=True)

    feature_1, out_1 = model(pos_1)
    feature_2, out_2 = model(pos_2)

    # [2*batch_size, dimension]
    out = torch.cat([out_1,out_2], dim=0)

    # [2*batch_size, 2*batch_size] -> torch.mm으로 전체 데이터에 대해서 내적 계산
    sim_matrix = torch.exp(torch.mm(out, out.t().contiguous() / temperature))

    # mask = (대각 값만 0).bool() -> 대각만 False
    mask = (torch.ones_like(sim_matrix) - torch.eye(2 * batch, device=sim_matrix.device)).bool()

    # [2*batch_size, 2*batch_size-1] -> 전체 데이터에서 자기 자신과의 내적계산을 뺌 = neg_sim에 해당
    neg_sim = sim_matrix.masked_select(mask).view(2 * batch, -1)

    # 일반적인 텐서의 행렬 곱셈(내적)이 아니라 element-wise 곱셈 활용 -> 두 행렬의 크기가 같을 때 동일한 위치의 원소끼리 곱
    # out_1 * out_2 -> 같은 데이터로부터 augmentation 된 것끼리만 연산 함 -> pos_sim 계산에 해당
    # sum(out_1 * out_2, dim=-1) -> 같은 행끼리 더함(dimension 요소들의 합)
    # pos_sim size = [2*batch_size,]
    pos_sim = torch.exp(torch.sum(out_1 * out_2, dim=-1) / temperature)

    # 각 augmented data에 대해서 pos_sim을 구하기 때문에 torch.cat 활용
    pos_sim = torch.cat([pos_sim, pos_sim], dim=0)

    # compute loss
    loss = (- torch.log(pos_sim / neg_sim.sum(dim=-1))).mean()
    train_optimizer.zero_grad()
    loss.backward()
    train_optimizer.step()

    total_num += batch_size
    total_loss += loss.item() * batch_size
    train_bar.set_description('Train Epoch: [{}/{}] Loss: {:.4f}'.format(epoch, epochs, total_loss / total_num))


'# test'
model.eval()
total_top1, total_top5, total_num, feature_bank = 0.0, 0.0, 0, []

with torch.no_grad():

    # generate feature bank
    for data, _, target in tqdm(memory_loader, desc='Feature extracting'):
        feature, out = model(data.cuda(non_blocking=True))
        feature_bank.append(feature)

    # [D, N]
    feature_bank = torch.cat(feature_bank, dim=0).t().contiguous()
    feature_labels = torch.tensor(memory_loader.dataset.targets, device=feature_bank.device)

    test_bar = tqdm(test_loader)

    for data, _, target in test_bar:
        data, target = data.cuda(non_blocking=True), target.cuda(non_blocking=True)
        feature, out = model(data)

        total_num += data.size(0)

        # compute cos similarity between each feature vector and feature bank ---> [B, N]
        sim_matrix = torch.mm(feature, feature_bank)

        # [B, K]
        sim_weight, sim_indices = sim_matrix.topk(k=k, dim=-1)


        break