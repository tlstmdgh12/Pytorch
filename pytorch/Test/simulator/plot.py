import torch
import warnings
import time
import os
import copy
import warnings
import numpy as np
import math
import pandas as pd
import tqdm
import Methodology.MoCo.Simulator.utils as util
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

Tr_Te_ratio = 7
data_path = 'D:\\Data\\signal_data\\array\\normalization\\10240'
mj_num = 1000
s_mi_num = 100
w_mi_num =100

Tr_x, Tr_y, Te_x, Te_y = util.Data_sampling(Tr_Te_ratio, data_path, mj_num, s_mi_num, w_mi_num)

tsne = TSNE(n_components=2, random_state=42, perplexity=30, n_iter=1000)
Te_x_reduced = tsne.fit_transform(Te_x)

colors = ['r', 'g', 'b', 'c', 'm', 'y', 'k']
class_names = ["N", "SB", "SI", "SO", "WB", "WI", "WO"]

# 차원 축소된 데이터 시각화
# plt.figure(figsize=(16, 9))

plt.figure(figsize=(15, 10))  # 플롯 크기 설정
scatter = plt.scatter(Te_x_reduced[:, 0], Te_x_reduced[:, 1], c=colors,  cmap='tab10', alpha=0.7, s=10)

# plt.colorbar(scatter, label="Class Label")
# plt.title("t-SNE Visualization of Test Data")
# plt.xlabel("t-SNE Component 1")
# plt.ylabel("t-SNE Component 2")
plt.show()

plt.figure(figsize=(12, 10),dpi=200)
for class_id in np.unique(Te_y):
    class_points = Te_x_reduced[Te_y == class_id]  # 해당 클래스 데이터
    plt.scatter(
        class_points[:, 0],  # t-SNE 1축
        class_points[:, 1],  # t-SNE 2축
        # label=class_names[class_id],  # 범례로 표시할 클래스 이름
        alpha=0.7,  # 투명도
        c=colors[class_id],
        s=5)  # 포인트 크기

# plt.legend(
#     title="Classes",  # 범례 제목
#     loc="upper right",  # 범례 위치 (위쪽 오른쪽)
#     fontsize=10,  # 범례 글꼴 크기
#     title_fontsize=12,  # 범례 제목 글꼴 크기
#     # bbox_to_anchor=(1.15, 1)  # 범례를 플롯 밖으로 배치
# )

plt.show()
plt_path = os.path.join('C:\\Users\\com\\Desktop\\pytorch\\plot', 'moco', 'ex_1.png')

plt.savefig(plt_path)
plt.close()


'#===================='

for idx, raw_signal in enumerate(Tr_x):

    break
    raw_signal

    for sig_idx in range(len(raw_signal)):
        # 원본 데이터
        raw_sig = raw_signal[sig_idx]

for i in range(len(Tr_x)):

    break
    print(i)
    ex = Tr_x[i]