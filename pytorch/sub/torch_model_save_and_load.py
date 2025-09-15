## model save 방법 1 - 파라미터만 저장
# torch.save(모델이 저장된 변수 이름.state_dict(), 모델이 저장될 디렉토리)
#torch.save(model.state_dict(), 'model.pt')

## model save 방법 2 - 모델 전체 저장
# torch.save(모델이 저장된 변수 이름, 모델이 저장될 디렉토리)
# torch.save(model, 'model.pt')

## model load 방법 1 - 파라미터만 저장된 경우 불러오기
# model = CNN() # 모델 선언 시의 파라미터 조건이 있던 경우 같이 추가
# model.load_state_dict(torch.load('model.pt')) # load 함수 내에 저장 디렉토리 작성

## model load 방법 2 - 모델 전체를 저장한 경우 불러오기
# model = torch.load('model.pt') # input으로 저장된 디렉토리만 지정하면 완료