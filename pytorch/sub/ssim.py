list_ = [2,3,4,5,6]

ex= list_[2:-1]

#SMOTE

'#2 Generated data - by SMOTE'
labels = [0, 1]
label_num = []

generated_x = []
generated_y = []

for i in range(len(labels)):
   label = np.where(y_train == labels[i])
   num = len(label[0])
   label_num.append(num)

for i in range(1, len(labels)):
   xclass, yclass = over.Get_minor_class(X_train, y_train, i)
   xsamp, ysamp = over.G_SM1(xclass, yclass, 5, generated_num, i)
   ysamp = np.array(ysamp)

   generated_x.append(xsamp)
    generated_y.append(ysamp)

G_x = np.vstack(generated_x)
G_y = np.hstack(generated_y)

augmentation#
Sum_Train_x = np.concatenate((X_train, G_x))
Sum_Train_y = np.concatenate((y_train, G_y))