'2025-07-02'

import pandas as pd
import numpy as np

train = pd.read_csv('C:\\Users\\신승호\\Desktop\\과제테스트\\타이타닉\\train.csv')
test = pd.read_csv('C:\\Users\\신승호\\Desktop\\과제테스트\\타이타닉\\test.csv')
submission = pd.read_csv('C:\\Users\\신승호\\Desktop\\과제테스트\\타이타닉\\submission.csv')


'#기본적인 데이터 분석'
train.head()
train.columns

train.info()
train.describe()
train.corr() # 변수 간의 상관관계 분석

train['Sex'].value_counts()
train['Embarked'].value_counts()

train_df = train.drop(['Name','Sex','Ticket'], axis=1)

train_df['Sex'] = train_df['Sex'].replace({'male':0, 'female':1})

train['Name'].value_counts()
len(train['Cabin'].unique())

train_df = train.drop(['Name','Ticket', 'Cabin'], axis=1)
train_df.info()

train_df['Sex'] = train_df['Sex'].replace({'male': 0, 'female': 1})

train_df["Embarked"].value_counts()
train_df['Embarked'] = train_df['Embarked'].replace({'S':0,'C':1,'Q':2})
train_df['Sex'].value_counts()

train_df['Embarked'] = train_df['Embarked'].astype(int)
train_df.corr()

train_df.info()