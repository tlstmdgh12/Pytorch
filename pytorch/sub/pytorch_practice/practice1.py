class calculator:
    def __init__(self):
        self.result= 0

    def add(self, num):
        self.result +=num
        return self.result

cal1=calculator()
cal1.add()

cal1=calculator()
cal2=calculator()

print(cal1.add(3))


# 사칙연산 클래스
class fourcal:
    def setdata(self,first,second):
        self.first = first
        self.second = second
    def add(self):
        result=self.first+self.second
        return result

b=fourcal()
a=fourcal()

a.setdata(4,2)
b.setdata(5,3)

print(a.add())
print(b.add())


#생성자(Constructor) = 객체가 생성되는 시점에 자동으로 객체변수가 호출되는 메서드 -> __init__
class Fourcal:
    def __init__(self,first,second):
        self.first=first
        self.second=second
    def add(self):
        result = self.first+self.second
        return result

a = Fourcal(1,2)
k=a.add()


# 클래스 상속
class MoreFourcal(Fourcal):
    pass

a=MoreFourcal(6,2)
k=a.add()

class Family:
    lastname='김'

a=Family()








