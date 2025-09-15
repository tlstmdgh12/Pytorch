#1 torch.ones_like(input) = input과 같은 사이즈의 입력값이 1인 tensor 만듦

#2 torch.eye(input) = input과 같은 사이즈의 대각선 1 나머지는 0인 tensor 만듦

'tensor에서 원하는 데이터 값 제거하는 방법 1'
#3 input.masked_select(mask) : boolean 데이터인 mask에 따라 input에서 faulse를 제거한 tensor 만듦