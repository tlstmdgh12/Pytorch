'#1 __init__ 없이 하는 방법 =============================================================================================='
class Fourcal1:
    def setdata(self,first, second):  # init를 활용하여 객체 생성시 자동으로
        self.first = first
        self.second = second

    def add(self):
        result = self.first + self.second
        return result

a = Fourcal1()      #1 - Fourcal1 class를 활용하여 a라는 객체 만들기
a.setdata(1,2)      #2 - 객체에 필요한 객체변수 할당
print(a.add())      #3 - 객체변수 할당 후 활용하고 싶은 함수 활용


'#2 __init__ 활용 ======================================================================================================='

# __init__(객체에 초깃값 설정) :객체가 생성될 때 객체의 변수 자동으로 호출되는 메소드

class Fourcal2:
    def __init__(self,first, second):  # init를 활용하여 객체 생성시 객체 변수를 자동으로 할당 해줌
        self.first = first
        self.second = second

    def add(self):
        result = self.first + self.second
        return result

a2 = Fourcal2(3,2)   #1 - a2라는 객체를 생성할 때 객체 변수를 할당해줌
print(a2.add())      #2 - 객체변수 할당 후 활용하고 싶은 함수 활용


class test_Fourcal2:
    def __init__(self,first, second):  # init를 활용하여 객체 생성시 자동으로
        self.first = first
        self.second = second
        self.raw_path = 'D:/Data/signal_data/csv/Raw_Data'

    def add(self):
        result = self.first + self.second
        return result

    def test_print(self):
        print(self.raw_path)


'#3 클래스의 상속 ========================================================================================================'

class Person:
    def __init__(self,name,age):
        self.name = name
        self.age = age

    def get_name(self):
        print(f'제 이름은 {self.name}입니다.')

    def get_age(self):
        print(f'제 나이는 {self.age}세 입니다.')


#Person 클래스를 상속하지 않은 경우 - 활용할 속성(객체 변수), 메소드(함수)를 전부 할당 해줘야함
class student:
    def __init__(self,name, age, score):
        self.name = name
        self.age = age
        self.score = score

    def get_name(self):
        print(f'제 이름은 {self.name}입니다.')

    def get_age(self):
        print(f'제 나이는 {self.age}세 입니다.')

    def get_score(self):
        print(f'제 점수는 {self.score} 입니다.')


#Person 클래스를 상속한 경우 - 부모 클래스의 속성과 매소드를 가져옴 - 추가 되는 것만 할당해주면 됨
class student(Person):
    def __init__(self,name,age, score):
        super().__init__(name,age)  #super().__init__() = 부모 클래스의 속성과 매소드를 불러와 해당 클래스에서도 사용 가능하도록 함
        # super(Classname, self).__init__(name, age)  python 2 문법

        self.score = score

    def get_score(self):
        print(f'제 점수는 {self.score} 점입니다.')


test = student('승호',10,100)

test.get_score()

'#4 __call__ 개념 ======================================================================================================'

'''
__call__ : class의 인스턴스를 함수로 취급하기 위해 씀 : 메소드를 안쓰고 인스턴스에 변수를 할당하여 활용 가능

'''

class Callmsg:

    def __init__(self):
        self.msg = "이 메세지는  : "

    def printmsg(self,user_msg):
        um = self.msg + user_msg
        return um

    # def __call__(self, user_msg):
    #     return self.printmsg(user_msg) + "__call__ 을 활용한 메세지 입니다"

    def __call__(self, user_msg):
        return self.printmsg(user_msg) + "__call__을 활용한 메세지입니다 :"

    def printmsg_2(self,user_msg):
        return self.printmsg(user_msg) + "__call__을 활용하지 않은 메세지입니다 :"


c1 = Callmsg()

c1('방금')                # call 활용 : 객체를 생성 후 함수처럼 바로 변수를 할당하여 활용가능(메소드를 활용하지 않아도 됨)

c1.printmsg_2('지금')     # call을 활용하지 않으면 메소드를 반드시 받아와서 활용해야됨




