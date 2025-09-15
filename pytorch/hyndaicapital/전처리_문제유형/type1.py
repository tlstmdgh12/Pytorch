'# 이상치 찾기'

'#익혀야하는 개념' \
'1. 분위 수 df.quantile[.분위수]' \
'2. 이상치 개념 q1 - 1.5(0.75분위수 - 0.25분위수) <  < q3+1.5(0.75분위수 - 0.25분위수)'

import pandas as pd
import numpy as np

train = pd.read_csv('C:\\Users\\com\\Desktop\\과제테스트\타이타닉\\train.csv')

print(train.shape)

train.info()

train.describe()

q1= train['Fare'].quantile(.25)
q3= train['Fare'].quantile(.75)

print(q1)
print(q3)

iqr = q3-q1
print(iqr)

q3+1.5*iqr
q1-1.5*iqr


outdata1= train[train['Fare'] > q3+1.5*iqr]
outdata2 = train[train['Fare']< q1-1.5*iqr]

print(len(outdata1))
print(len(outdata2))


print(a.shape)



