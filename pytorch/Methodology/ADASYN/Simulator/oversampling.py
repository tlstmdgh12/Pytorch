import numpy as np
from sklearn.neighbors import NearestNeighbors


def ADASYN_oversampling(Train_x, minor_index, knn_minor_ratio_normal_int, k, cl):
    # fitting the model
    knn = NearestNeighbors(n_neighbors=k+1, n_jobs=1)
    knn.fit(Train_x)
    k_dist, k_ind = knn.kneighbors(Train_x)

    minor_k_ind = k_ind[minor_index] # (minor 데이터 + minor 데이터의 이웃들)

    base_indice = minor_k_ind[:,0]  # minor 데이터만 따로 분리

    sum_samples = np.empty((0,10240)) # sample을 추가시킬 빈 array 생성

    for i in range(len(minor_k_ind)):

        # base_indices = np.random.choice(base_indice,knn_minor_ratio_normal_int[0])
        base_indices = np.repeat(base_indice[i],knn_minor_ratio_normal_int[i])

        neighbor_indices = np.random.choice(list(range(1, k+1)), knn_minor_ratio_normal_int[i])

        X_base = Train_x[base_indices]

        neighbor_index = k_ind[base_indices, neighbor_indices]
        # X_neighbor = Train_x[k_ind[base_indices, neighbor_indices]]
        X_neighbor = Train_x[neighbor_index]

        samples = X_base + np.multiply(np.random.rand(knn_minor_ratio_normal_int[i], 1),
                    X_neighbor - X_base)

        sum_samples = np.append(sum_samples, samples, axis=0)

    return sum_samples, [cl]* len(sum_samples)

def Generate_data(Train_x, Train_y, k):
    labels = [0, 1, 2, 3, 4, 5, 6]
    label_num = []

    # 생성되는 x,y 저장
    generated_x = []
    generated_y = []

    for i in range(len(labels)):
        label = np.where(Train_y == labels[i])
        num = len(label[0])
        label_num.append(num)

    ## ADASYN 계산용 -----------------------------------------------------------
    for i in range(1, len(labels)):

        # minor 클래스만 따로 분리하기 위해서 인덱스를 구함
        minor_index = np.where(Train_y == i)[0]

        # 모든 클래스에 대해서 이웃 계산
        nn = NearestNeighbors(n_neighbors=k + 1, n_jobs=1)
        nn.fit(Train_x)
        dist, ind = nn.kneighbors(Train_x)  # 모든 클래스에 대한 이웃
        ind = ind[:, 1:]
        knn_ind = ind[minor_index]  # 모든 데이터의 이웃 중 minor 클래스의 이웃만 따로 분리

        # 요소값을 찾기 위해서 array->list로, array로만 하면 (x,y)중 하나 있어도 있다고 판단함
        minor_index_list = minor_index.tolist()
        knn_ind_list = knn_ind.tolist()

        knn_minor_list = []  # 이웃 중 minority인 이웃의 수를 계산하기 위한 list

        # knn_ind_list의 각 요소값들이 이웃이면 1 아니면 0으로 표현
        for g in knn_ind_list:
            for j in g:
                if j in minor_index_list:
                    knn_minor_list.append(1)
                else:
                    knn_minor_list.append(0)

        knn_minor = np.array(knn_minor_list)  # 이웃이 minor면 1 아니면 0
        knn_minor = knn_minor.reshape(-1, k)
        knn_minor_sum = knn_minor.sum(axis=1)  # 이웃이 minority인 갯수

        knn_minor_ratio = knn_minor_sum / k

        if np.sum(knn_minor_ratio) > 0:
            knn_minor_ratio_normal = knn_minor_ratio / (np.sum(knn_minor_ratio))

            G = len(Train_x) - label_num[k]  # G = 다수 클래스 갯수 - 소수 클래스 갯수

            knn_minor_ratio_normal_int = np.round((G * knn_minor_ratio_normal), 0).astype(int)

            xsamp, ysamp = ADASYN_oversampling(Train_x, minor_index, knn_minor_ratio_normal_int, k, i)
            ysamp = np.array(ysamp)

            generated_x.append(xsamp)
            generated_y.append(ysamp)

    G_x = np.vstack(generated_x)
    G_y = np.hstack(generated_y)

    return G_x, G_y
