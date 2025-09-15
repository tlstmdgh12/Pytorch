'# 이상치 처리'
def outlier(x, x_columns):
    x = x.loc[:,x_columns]
    x_unique = x.unique()
    x_unique = np.sort(x_unique)[::-1] #array 내림차순

    return x_unique
def outlier_count(x, x_columns):
    x = x.loc[:,x_columns]
    x_unique = x.value_counts()

    return x_unique

X2_unique =outlier(train_x, 'X2') # 8262 -> 좌우 평균 값으로 조정
X3_unique =outlier(train_x, 'X3') # 8258 -> 좌우 평균 값으로 조정
X13_unique =outlier(train_x, 'X13') # 1*1e6이상 처리
X14_unique =outlier(train_x, 'X14')
X15_unique =outlier(train_x, 'X15')
X16_unique =outlier(train_x, 'X16')
X17_unique =outlier(train_x, 'X17')
X18_unique =outlier(train_x, 'X18')

X2_unique_te =outlier(test_x, 'X2')
X3_unique_te =outlier(test_x, 'X3')
X13_unique_te =outlier(test_x, 'X13')
X14_unique_te =outlier(test_x, 'X14')
X15_unique_te =outlier(test_x, 'X15')
X16_unique_te =outlier(test_x, 'X16')
X17_unique_te =outlier(test_x, 'X17')
X18_unique_te =outlier(test_x, 'X18')

train_x.loc[train_x.values == 8000, 'X2']
ex_np = ex.to_numpy()
ex_np_index = np.where(ex_np == 'True')

ex = train_x[train_x.values == 110630 , 'Serial Number']


# list안의 dataframe shuffle
def shuffle_dataframe(df):
    return df.sample(frac=1).reset_index(drop=True)

# adjust_train 리스트의 각 DataFrame을 셔플
tr_x_shuffle = [shuffle_dataframe(df) for df in train_x_by_serial]

