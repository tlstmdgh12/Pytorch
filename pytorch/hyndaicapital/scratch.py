import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.tree import DecisionTreeRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import MinMaxScaler

print(dir(pd))
#데이터 로드
train =pd.read_csv('C:\\Users\\com\\Desktop\\과제테스트\타이타닉\\train.csv')
test =pd.read_csv('C:\\Users\\com\\Desktop\\과제테스트\타이타닉\\test.csv')
submission =pd.read_csv('C:\\Users\\com\\Desktop\\과제테스트\타이타닉\\submission.csv')


scaler = MinMaxScaler()
ex = scaler.fit_transform(train[['SibSp']])

ex = train[['SibSp']]
ex_2 = train['SibSp']


ex = train[train["SibSp"] =='1']

train = train.drop('Cabin', axis=1)
train = train.fillna(train['Age'].mean())

print(train['Age'].mean())

top10 = train.sort_values(['Age'], ascending=False).reset_index(drop=True)

top10['Age'].head(10)
top10['Age'].unique()

print(top10['Age'].isnull().sum())



train.isnull().sum()
scaler = MinMaxScaler()
train['Fare']=scaler.fit_transform(train[['Fare']])
train.drop('age')
train.drop(subset='age')
ex = train['age']


a = train['SibSp'].std()
print(a)

print(round(1.234245,1))

#1 기본 shape 확인
print(train.shape)
train.head()
train['Age'].unique()
train['Age'].value_counts()
train.describe()

#2 결측치 확인 -> 결측치 확인하고자 할 때 자연스럽게 columns도 확인 가능
train.info()
train.isnull().sum()

#3 결측치 채우기 -> 연속형 = 평균 / 범주형 = 최빈값
train['Age'] = train['Age'].fillna(value = train['Age'].mean())

print(train['Age'].mean())



train['Age'].plot(kind='hist')

print(train['Age'])

train['Cabin'].value_counts()
train['Cabin'].unique()


train.info()


train.shape
train.columns

ex = train.drop('Name', axis=1)
ex_2 = ex.dropna(subset=['Cabin'])
ex.dropna(subset=['Cabin'])

print(ex.shape)

ex.isnull().sum()












