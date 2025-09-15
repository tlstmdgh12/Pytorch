import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.tree import DecisionTreeRegressor
from sklearn.preprocessing import StandardScaler
#데이터 로드
train =pd.read_csv('C:\\Users\\com\\Desktop\\과제테스트\\타이타닉\\train.csv')
test =pd.read_csv('C:\\Users\\com\\Desktop\\과제테스트\\타이타닉\\test.csv')
submission =pd.read_csv('C:\\Users\\com\\Desktop\\과제테스트\\타이타닉\\submission.csv')


'# 기본적인 데이터 분석'
print(train.shape)    # 기본 shape
train.head            # 대락적인 데이터 꼴
train.info()          # 결측치 확인 + columns

train.corr()          # 상관관계 계산
train.columns         # 열 이름 출력 -> info로 다 확인 가능
train.describe()




'# 인덱싱'
train.loc[0:4]                  # 첫 4개 행 반환
train.loc[0:4,['Input_V', 'A']] # 첫 4개 행을 반환하되, Input_V와 A열만 반환 -> 열은 변수 이름을 활용해야됨
train.iloc[-4, 0:2]             # 첫 4개 행 반환 + 첫 두 개열 / iloc = location index에 특화


'#결측치 확인 후 각 변수 별 갯수 및 고유 값 확인'

is_null = train.isnull()        # isnull() = dataframe을 구성하는 각 element가 빈칸이면 True 반환 아니면 False
is_null_np = is_null.to_numpy() # numpy로 변환
exists_null = is_null_np.any()  # any() = data에 빈칸이 하나라도 존재하면 True, 아니면 False
train.isnull().values.any()     # 위에 것들을 한번에

train['Pclass'].unique()
train['Pclass'].value_counts()

'# 결측치 처리 즉 결측치를 어떻게 대체 할 지 생각 -> ' \
'(1) 필요없는 변수는 제거/' \
'(2) 기본적으로 범주형 = 최빈값 / 연속형 = 평균으로 대체' \
'(3) 이때 각 변수별로 다르게 처리 할 수 있으면 best ex) 타이타닉 같은 경우 등급에 따른 생존률이 의미 있을 수 있기 때문에' \

'#object to int'
# ex = df['Sex'] = df['Sex'].replace({'male': 1, 'female': 2})

# 연속형 -> 평균으로 대체
train['Age'] = train['Age'].fillna(value = train['Age'].mean())
train['Age'].isna()


'# 결측치 제거'
train.drop(labels='변수명', axis=1)  #axis=0 -> 행 /axis=1 열
# ex
# df.drop('A', axis=1)     # 'A'라는 열 삭제
# df.drop([0, 1], axis=0)  # 0번, 1번 행 삭제

train.fillna(value=0)

print(train['Pclass'].unique())
print(train['Pclass'].value_counts())

a = train.pivot_table(values = 'Age' ,index =  'Pclass', aggfunc='mean')

train_age_null = train[train['Age'].isnull()]

train_age_null_pclass1 = train_age_null[train_age_null['Pclass']==1]
train_age_null_pclass2 = train_age_null[train_age_null['Pclass']==2]
train_age_null_pclass3 = train_age_null[train_age_null['Pclass']==3]

train_age_null_pclass1['Age'] = train_age_null_pclass1['Age'].fillna(value='30')
train_age_null_pclass2['Age'] = train_age_null_pclass2['Age'].fillna(value='38')
train_age_null_pclass3 = train_age_null_pclass3.fillna(value='38')

train_age_null = train.dropna(subset=['Age'])

print(train_age_null)

train_age_null_pclass2['Age'].unique()

train_contcat = pd.concat([train_age_null,train_age_null_pclass1,train_age_null_pclass2,train_age_null_pclass3])

train_contcat.info()
train_contcat = train_contcat.astype({'Age':'int'})

train_contcat = train_contcat.drop('Cabin', axis=1)
len(train_contcat['Ticket'].unique())

train_contcat = train_contcat.drop('Ticket', axis=1)
train_contcat['Embarked'].value_counts()

train_contcat['Embarked'] = train_contcat['Embarked'].fillna(value='S')

ex = pd.get_dummies(train_contcat)
ex_2 = pd.get_dummies(train_contcat['Embarked'],prefix='Embarked',drop_first=True)


#정규화

train_contcat =  train_contcat.drop('PassengerId', axis=1)

scaler = StandardScaler()
train_contcat['Fare'] = scaler.fit_transform(train_contcat[['Fare']])
train_Fare = scaler.fit_transform(train_contcat[['Fare']])

train_contcat = pd.get_dummies(train_contcat)

train_x = train_concat.d

submission.to_csv('')







