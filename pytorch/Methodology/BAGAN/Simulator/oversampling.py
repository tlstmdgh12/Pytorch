import os
import torch
import numpy as np
import pytorch.Methodology.BAGAN.Simulator.train as tr
import pytorch.Methodology.BAGAN.Simulator.model as model

def oversampling(distribution_dir, device, enc_dec_dir, generator_model, generated_num, class_range=[1, 2, 3, 4, 5, 6]):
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
    distribution = tr.distritubtion_load(distribution_dir)

    # ✅ 학습된 Generator 로드
    G = model.Generator().to(device)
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
