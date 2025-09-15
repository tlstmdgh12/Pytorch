from torch.utils.data.distributed import DistributedSampler

#pytorch gpu 확인
USE_CUDA = torch.cuda.is_available()
print(USE_CUDA)

device = torch.device('cuda:0' if USE_CUDA else 'cpu')
print('학습을 진행하는 기기:',device)

'''
## sampler와 num_workers 적용 전
trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=False, transform=transform)
trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, shuffle=True)


## 적용 후
trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=False, transform=transform)
train_sampler = DistributedSampler(trainset)
trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True, sampler=train_sampler)
'''
