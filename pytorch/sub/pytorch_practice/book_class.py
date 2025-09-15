class DataPreprocessing:
    def __init__(self,data,target):   # __init__ : 인스턴스를 만들때 호출되는 메서드
        self.data=data
        self.target=target
        self.num_instances = self.data.shape[0]
        self.num_features = self.data.shape[1]

    def minmax(self):
        for i in range(self.num_features):
            col = self.data[:,i]
            self.data[:,i] = (self.data[:,i]-np.min(col))/(np.max(col)-np.min(col))
        return self

    def normalization(self):
        for i in range(self.num_features):
            col = self.data[:,i]
            mu, sigma = np.mean(col),np.std(col)
            self.data[:,i]=(self.data[:,i]-mu)/sigma
        return self

    def scaler(self,scaling=None):
        if scaling=='minmax':
            self.minmax()
        elif scaling =='standard':
            self.normalization()
        else:
            pass
        return self.data

#------------------------------
data=np.random.normal(0,10,(5,5))
target=np.random.normal(0,1, 5)

data_processor = DataPreprocessing(data,target) #객체 생성
data = data_processor.scaler('minmax')

#클래스 상속
class DataPipeline(DataPreprocessing):
    def __init__(self,data):
        self.data=data
        self.num_features = self.data.shape[1]

pipe = DataPipeline(data)

data = pipe.scaler('minmax')

# 클래스 상속 super()활용-----------------
class Parent:
    def __init__(self, p1, p2):
        '''super()를 사용하지 않으면 overriding(덮어쓰기) 됩니다.'''
        self.p1 = p1
        self.p2 = p2


class Child(Parent):
    def __init__(self, c1, **kwargs):
        super(Child, self).__init__(**kwargs)
        self.c1 = c1
        self.c2 = "This is Child's c2"
        self.c3 = "This is Child's c3"


child = Child(p1="This is Parent's p1",
              p2="This is Parent's p1",
              c1="This is Child's c1")

print(child.p1)
print(child.p2)
print(child.c1)
print(child.c2)
print(child.c3)

# python 2 문법
super(ClassName, self).__init__()
super(ClassName, self).__init__(**kwargs)

# python 3 문법
super().__init__()
super().__init__(**kwargs)













