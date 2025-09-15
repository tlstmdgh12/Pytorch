import argparse    # 1. argparse를 import한다.

parser = argparse.ArgumentParser(description='이 프로그램의 설명(그 외 기타등등 아무거나)')    # 2. parser를 만든다.

# 3. parser.add_argument로 받아들일 인수를 추가해나간다.
# parser.add_argument('arg1', help='이 인수의 설명(그 외 기타등등 아무거나)')    # 필요한 인수를 추가
# parser.add_argument('arg2', help='foooo')
parser.add_argument('--arg3', dest='sum', default=3)            # 옵션 인수(지정하지 않아도 괜칞은 인수를 추가
parser.add_argument('-a', '--arg4', default=4)      # 자주 사용하는 인수라면 약칭이 있으면 사용할 때 편리하다



if __name__=='__main__':
    args = parser.parse_args()  # 4. 인수를 분석

    # print('arg1=' + args.arg1)
    # print('arg2=' + args.arg2)
    print('arg3=' , args.sum)
    print('arg4=' , args.arg4)





