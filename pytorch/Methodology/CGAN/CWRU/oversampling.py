import os
import torch
import numpy as np

def Oversamp_signal(netG, device, cgan_dir, model_name,  generated_num, class_condition):

    # G의 input이 될 condition variable(labels) 생성기 - size(6,6)
    onehot = torch.zeros(7, 7).scatter_(1, torch.tensor([0, 1, 2, 3, 4, 5, 6]).view(7, 1), 1)  # scatter_()

    # latent variable(z)
    z = torch.randn(generated_num, 100, 1, device=device)  # sample_num = 생성 갯수

    # random condition(y)
    condition_gen = (np.full(generated_num, 1) * class_condition).squeeze()   # condition(signal type label 순서) = SB(1),SI(2),SOD(3),WB(4),WI(5),WOD(6)
    condition_gen = torch.Tensor(condition_gen).type(torch.LongTensor)

    # condition_gen(ramdom condition(y))을 G에 들어갈 수 있는 shape으로 변형
    G_y = onehot[condition_gen].to(device)
    G_y = G_y.view(-1, 7, 1)

    # 모델 불러오기
    model_G = netG

    # os.chdir('C:/Users/com/Desktop/pytorch/model/save/CGAN')
    # PATH = os.getcwd()
    load_path = os.path.join(cgan_dir,model_name)

    model_state_dict = torch.load(load_path, map_location=device)
    model_G.load_state_dict(model_state_dict)

    # 불러온 모델 사용하여 signal 생성하고 csv로 저장 ------------------------------------------------------------------------
    with torch.no_grad():
        model_G.eval()
        generated_signal = model_G(z, G_y).detach().cpu()

    generated_signal = generated_signal.numpy().squeeze()
    generated_y = np.full((generated_num,), class_condition)

    return generated_signal, generated_y