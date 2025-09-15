import argparse
"""


"""

class Args():

    epoch = 10
    batch_size = 100

args = Args()

# 인자값을 받을 수 있는 인스턴스 생성
parser = argparse.ArgumentParser(description='Argparse Tutorial')

args.batch_size


# 입력받을 인자값 설정 (default 값 설정가능)
parser.add_argument('--epoch',        type=int,   default=150, help='반복 횟수')
parser.add_argument('--batch_size',   type=int,   default=128, help='배치 사이즈')
parser.add_argument('--lr_initial',   type=float, default=0.1, help='초기 learning_rate')
parser.add_argument('--plus',         action='store_true', help="use moco v2 data augmentation")


# args 에 위의 내용 저장
args = parser.parse_args()

# 입력받은 인자값 출력
print(args.epoch)
print(args.batch_size)
print(args.lr_initial)
print(args.plus)


# 아래와 같이 명령시에 직접 값을 설정해 적용할 수 있다.

#$ python 경로.py --epoch=256 --batch_size 64 --lr_initial 0.1111
















































































