import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import MinMaxScaler

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

import matplotlib.pyplot as plt


train =pd.read_csv('C:\\Users\\com\\Desktop\\과제테스트\\타이타닉\\train.csv')
test =pd.read_csv('C:\\Users\\com\\Desktop\\과제테스트\\타이타닉\\test.csv')
submission =pd.read_csv('C:\\Users\\com\\Desktop\\과제테스트\\타이타닉\\submission.csv')

'#1 기본 체크 사항'

print(train.shape)
print(test.shape)
print(submission.shape)

print(train.columns)
print(test.columns)

print(train.info())
print(train.isnull().sum())

'#2 확실히 필요없는 변수(feature) 제거'

train.corr()
train.info()
print(train['Ticket'].unique())

train = train.drop(['PassengerId','Ticket','Cabin'], axis=1)
test = test.drop(['PassengerId','Ticket','Cabin'], axis=1)
test = test.drop(['Embarked','Name'], axis=1)

test.isnull().sum()
test['Fare'].value_counts()
test['Fare'] = test['Fare'].fillna(7.75)

'#결측지 중 Age 변수는 pclass와 가장 관련성이 높기 때문에 pclass에 따라 결측치를 채움'
train.pivot_table(values='Age', index='Pclass', aggfunc='mean')
test.pivot_table(values='Age', index='Pclass', aggfunc='mean')


'# class1 = 38 / class2 =30 / class3 = 25' \
'  test -> class1 = 40 / class2 = 28 / class3 = 24'

train_null_age = train[train['Age'].isnull()]
train_drop = train.dropna(subset=['Age'])
pclass_3 = train_null_age[train_null_age['Pclass']==3]
pclass_2 = train_null_age[train_null_age['Pclass']==2]
pclass_1 = train_null_age[train_null_age['Pclass']==1]

pclass_3['Age'] = pclass_3['Age'].fillna(25)
pclass_2['Age'] = pclass_2['Age'].fillna(30)
pclass_1['Age'] = pclass_1['Age'].fillna(38)

train_concat = pd.concat([pclass_3,pclass_2,pclass_1,train_drop])

test_null_age = test[test['Age'].isnull()]
test_drop = test.dropna(subset=['Age'])
pclass_3 = test_null_age[test_null_age['Pclass']==3]
pclass_2 = test_null_age[test_null_age['Pclass']==2]
pclass_1 = test_null_age[test_null_age['Pclass']==1]

pclass_3['Age'] = pclass_3['Age'].fillna(24)
pclass_2['Age'] = pclass_2['Age'].fillna(28)
pclass_1['Age'] = pclass_1['Age'].fillna(40)

test_concat = pd.concat([pclass_3,pclass_2,pclass_1,test_drop])


train_concat.concat = train_concat.astype({'Age':'int'})

train_concat = train_concat.drop(['Embarked','Name'], axis=1)

train_concat = pd.get_dummies(train_concat)
test_concat = pd.get_dummies(test_concat)

print(test_concat.info())
print(test_concat.head(5))
train_concat.columns


#정규화

x = train_concat.drop('Survived', axis=1)
y = train_concat['Survived']

te_x = test_concat


tr_x, valid_x, tr_y, valid_y = train_test_split(x, y, test_size=0.2)


#모델 학습 및 평가
model = DecisionTreeClassifier()
model.fit(tr_x,tr_y)
pred_y = model.predict(valid_x)

accuracy = accuracy_score(pred_y, valid_y)
print(accuracy)

test_pred_y = model.predict(te_x)


train_concat_np = scaler.fit_transform(train_concat)
print(type(train_concat))

test_for_save =pd.read_csv('C:\\Users\\com\\Desktop\\과제테스트\\타이타닉\\test.csv')

submission = pd.DataFrame({'PassengerId' :test_for_save['PassengerId'], 'Survived':test_pred_y })

submission.to_csv()

