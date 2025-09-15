import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
import tensorflow as tf
import matplotlib.pyplot as plt



# Input Maker
dir_path = 'C:\\Users\\com\\Desktop\\Hack\\data\\CNN\\x'
n = 0
x_input = np.array([])
y_val = list()
m_dict = {'T8': 16,
          'T10': 10,
          'T11': 8,
          'T12': 6}

test_set = [5, 6, 7, 8]
test_input = np.array([])
test_y = list()
for (root, directories, files) in os.walk(dir_path):
    for file in files:
        if '.csv' in file:
            file_path = os.path.join(root, file)

            case = int(file_path.split('case')[1].split('_')[0])
            run = int(file_path.split('run')[1].split('\\')[0])
            m_1 = file_path.split('\\')[2].split('_')[0]
            m_2 = file_path.split('\\')[2].split('_')[1]
            m_3 = file_path.split('\\')[2].split('_')[2]
            t = int(file_path.split('_')[-1].split('.')[0])

            if t == 2:
                continue

            df = pd.read_csv(f'{file_path}')
            input_arr = np.array(df[[' C1', ' A1', ' A2']][200:2000])
            input_arr = input_arr.reshape(1, 1800, 3)

            if (case == 4) & (run in test_set):
                pass
            else:
                if n == 0:
                    x_input = input_arr
                else:
                    x_input = np.vstack((x_input, input_arr))
                n += 1

                tool_file = pd.read_csv('../../Hack/CNN/cutting_tool_data.csv')

                tool_df = tool_file[(tool_file[f'case_{case}'] == 1) &
                                (tool_file[f'tr_{m_dict[m_3]}'] == 1)&
                      (tool_file[f'run'] == run+1)]
                diff = abs(tool_df['nom_cross'].values[0] - tool_df['real_cross'].values[0])
                y_val.append(diff)


y_val = np.array(y_val)
X_train, X_test, y_train, y_test = train_test_split(x_input, y_val, test_size=0.2, random_state=42)
print(X_train)

# # CNN 모델 정의
# model = tf.keras.Sequential([
#     tf.keras.layers.Conv1D(filters=32, kernel_size=3, activation='relu', input_shape=(1800, 3)),
#     tf.keras.layers.MaxPooling1D(pool_size=2),
#     tf.keras.layers.Flatten(),
#     tf.keras.layers.Dense(64, activation='relu'),
#     tf.keras.layers.Dense(1, activation='linear')  # 이진 분류를 위해 softmax 활성화 함수 사용
# ])

model = tf.keras.Sequential()
model.add(tf.keras.layers.Conv1D(32,  kernel_size=3, padding='same', input_shape=(1800, 3)))
model.add(tf.keras.layers.LeakyReLU(alpha=0.2))
model.add(tf.keras.layers.Conv1D(64,  kernel_size=3, padding='same'))
model.add(tf.keras.layers.LeakyReLU(alpha=0.2))
model.add(tf.keras.layers.MaxPooling1D(pool_size=2, strides=1, padding='same'))
model.add(tf.keras.layers.Conv1D(128,  kernel_size=3, padding='same'))
model.add(tf.keras.layers.LeakyReLU(alpha=0.2))
model.add(tf.keras.layers.MaxPooling1D(pool_size=2, strides=1, padding='same'))
model.add(tf.keras.layers.Flatten())
model.add(tf.keras.layers.Dense(64, activation='relu'))
model.add(tf.keras.layers.Dense(32, activation='relu'))
model.add(tf.keras.layers.Dense(1, activation='relu'))


es = tf.keras.callbacks.EarlyStopping(monitor='loss', verbose=2, patience=40, mode='auto')
mc = tf.keras.callbacks.ModelCheckpoint(f"CNN_Model.h5", monitor='loss', verbose=2,
                                        save_best_only=True)
optimizer = tf.keras.optimizers.Adam(learning_rate=0.001)
model.compile(optimizer='adam', loss='mean_squared_error', metrics=['mae'])
model_fit = model.fit(X_train, y_train, epochs=10000, verbose=1, callbacks=[es, mc])

# ##학습 곡선
# fig, loss_ax = plt.subplots()
# loss_ax.plot(model_fit.history['loss'], 'y')
# loss_ax.plot(model_fit.history['val_loss'], 'r')
# plt.savefig(f'CNN_PLOT.png')

# # 모델 컴파일
# model.compile(optimizer='adam', loss='mean_squared_error', metrics=['mae'])
#
# # 모델 훈련
# model_fit = model.fit(X_train, y_train, epochs=500, batch_size=32, validation_data=(X_test, y_test))



