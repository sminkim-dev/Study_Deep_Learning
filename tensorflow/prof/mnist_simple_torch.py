import torch
import torch.nn as nn
from torchvision import datasets

# 데이터 읽기 (0~1 정규화, 784차원으로 펼치기)
train = datasets.MNIST("./data", train=True, download=True)
test = datasets.MNIST("./data", train=False, download=True)
x_train, t_train = train.data.reshape(-1, 784).float() / 255, train.targets  
x_test, t_test = test.data.reshape(-1, 784).float() / 255, test.targets
# target 값을 one hot encoding이 아니라 레이블값 그대로 사용 
# ..\ch04\CrossEntropy손실함수에서 y의 모든 값들에 대해 log연산--낭비.docx 참고


# 신경망: 784 -> 50 -> 10
#model = nn.Sequential(nn.Linear(784, 50), nn.ReLU(), nn.Linear(50, 10))
model = nn.Sequential(nn.Linear(784, 100), nn.ReLU(), nn.Linear(100, 50), nn.ReLU(), nn.Linear(50, 10))
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

# 학습
for i in range(10000):
    idx = torch.randint(0, 60000, (100,))      # 미니배치 100개
    loss = loss_fn(model(x_train[idx]), t_train[idx])

    optimizer.zero_grad()   # 이전 반복에서 계산해 둔 기울기(gradient)를 0으로 지우는 코드.
                            # PyTorch는 loss.backward()를 부를 때마다 기울기를 새로 쓰지 않고 기존 값에 더함(누적).
    loss.backward()         # 오차역전파
    optimizer.step()        # 가중치 갱신

    if i % 600 == 0:                           # 1에폭마다 정확도 출력
        with torch.no_grad():
            train_acc = (model(x_train).argmax(1) == t_train).float().mean()
            test_acc = (model(x_test).argmax(1) == t_test).float().mean()
        print(f"{i:5d}  loss {loss.item():.4f}  train {train_acc:.4f}  test {test_acc:.4f}")
