import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier

train = pd.read_csv('C:\\Users\\com\\Desktop\\과제테스트\\타이타닉\\train.csv')
test = pd.read_csv('C:\\Users\\com\\Desktop\\과제테스트\\타이타닉\\test.csv')
submission = pd.read_csv('C:\\Users\\com\\Desktop\\과제테스트\\타이타닉\\submission.csv')

len(train.columns)
len(test.columns)
test.columns

train = train.drop(['PassengerId','Name','Ticket','Embarked','Cabin'], axis=1)
test = test.drop(['PassengerId','Name','Ticket','Embarked','Cabin'], axis=1)

print(f'train shape : {train.shape}')
print(f'test shape : {test.shape}')

submission['Survived'].value_counts()
