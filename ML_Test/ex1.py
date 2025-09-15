import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

train = pd.read_csv('C:\\Users\\신승호\\Desktop\\과제테스트\\타이타닉\\train.csv')
test = pd.read_csv('C:\\Users\\신승호\\Desktop\\과제테스트\\타이타닉\\test.csv')
submission = pd.read_csv('C:\\Users\\신승호\\Desktop\\과제테스트\\타이타닉\\submission.csv')

'#기본적인 데이터 분석'
train.head()
train.columns
train.info() #전반적인 정보 파악 -> info 쓰면 columns을 썼을때 정보까지 파악됨

# 결측치를 처리 해줘야겠지
len(train['Name'].unique())
len(train['Sex'].unique())

train['Sex'].value_counts() # 각 값(value)의 갯수(counts) 체크

len(train['Embarked'].unique())
train['Embarked'].unique()
train['Sex'].value_counts()

##각 변수 type 변환(object를 int로 바꾸는 작업 수행)

#일단 type object인 애들 버리기
train_df = train.drop(['Name','Ticket', 'Cabin'], axis=1)

#성별은 0,1로 대체
train_df['Sex'] = train_df['Sex'].replace({'male': 0, 'female': 1})

print(train_df.info())
print(train.head())
(train['Sex'].unique())
print(train_df['Embarked'].unique())

train_df.loc[(train_df['Embarked'] =='S'), 'Embarked'] = 0
train_df.loc[(train_df['Embarked'] =='Q'), 'Embarked'] = 1
train_df.loc[(train_df['Embarked'] =='C'), 'Embarked'] = 2

train_df['Embarked'].unique()
train_df.info()

print(train_df.shape)
train_df.isnull()

ex = train_df.drop('Embarked', axis=1)  # 'A'라는 열 삭제
ex.corr()

ex_2 = train_df.dropna(subset='Embarked',axis=0)
ex_2.corr()


train.head()
train.info()
train.columns


ex_2.pivot_table(values='Age', index='Pclass', aggfunc = 'mean')

#object 얘내들을 일단 해결해야돼
len(train['Name'].unique())
len(train['Embarked'].unique())
train['Embarked'].value_counts()

#Embarked는 데리고 가야돼 -> 이걸 바꿔야돼

train_df.pivot_table(values='Age', index='Pclass', aggfunc='mean') #values = 구하고싶은 대상, index = 그룹화 기준, aggfunc = 집계 방식

print(len(train['Name'].unique()))
train['Embarked'].value_counts()

train.head
train.columns
train.describe()

import pandas as pd

print(train.shape)
print(test.shape)
print(submission.shape)

train.corr()

train.loc[1:2, 0:2]
train.iloc[1:2, 0:2]

import pandas as pd
