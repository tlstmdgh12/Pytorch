import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, mean_squared_error


train = pd.read_csv('C:\\Users\\com\\Desktop\\과제테스트\\보스턴\\train.csv')
test = pd.read_csv('C:\\Users\\com\\Desktop\\과제테스트\\보스턴\\test.csv')
submission = pd.read_csv('C:\\Users\\com\\Desktop\\과제테스트\\보스턴\\sample_submission.csv')

print(train.shape)
print(test.shape)
print(submission.shape)

ex = train[(train['B']>=390) & (train['MEDV']>=40)]
ex_2 = train[train['B']>=390]
ex_3 = ex_2[train['MEDV']>=40]


train[train[]]
# df[(df['f4'] == 'ISFJ') & (df['city'] == '경기')]
train.head()
train.columns
train.info()
train.corr()

'# ID 변수 제거'
train = train.drop('ID', axis=1)
test = test.drop('ID', axis=1)

q3 = train['CRIM'].quantile(.75)
q1 = train['CRIM'].quantile(.25)

IQR_crim = train['CRIM'].quantile(.75) - train['CRIM'].quantile(0.25)
print(IQR_crim)

a = train[(q1-1.5*IQR_crim<train['CRIM'])&(train['CRIM']<q3+1.5*IQR_crim)]

print(a.shape)
a = train[train['CRIM']<q3+1.5*IQR_crim]

train.plot(kind='hist', x='CRIM', y='MEDV')

# train.pivot_table(values = )
###################

features = train.columns

def outlier(df):
    for feature in features:

        q3 = df[feature].quantile(0.75)
        q1 = df[feature].quantile(0.25)

        iqr = q3-q1

        df = df[(q1-15*IQR_crim<df[feature])&(df[feature]<q3+15*IQR_crim)]

    return df


ex = outlier(train)

train.isnull().sum()

train.head()



'# 정규화'

scaler = StandardScaler()
ex_scaler = scaler.fit_transform(train)


train_x,valid_x,train_y, valid_y = train_test_split(x,y, test_size=0.3)


np.random.shuffle(ex_scaler)

tr_valid_ratio = int(len(ex_scaler)*0.7)

train_x,train_y = ex_scaler[:tr_valid_ratio,:-1], ex_scaler[:tr_valid_ratio,-1]
valid_x,valid_y = ex_scaler[tr_valid_ratio:,:-1], ex_scaler[tr_valid_ratio:,-1]

print((len(ex_scaler)*0.7))







