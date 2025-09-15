import os
import numpy as np
import pandas as pd


x = np.load('D:\\Data\\CWRU\\not_normalize\\10240\\N\\N_x.npy')
x = x.reshape(-1,1)



df_3 = pd.DataFrame(x)
df_3.to_csv('D:\\Data\\CWRU\\csv\\N.csv')