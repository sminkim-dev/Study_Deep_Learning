import torch
import torch.nn as nn
from torchvision import datasets

device = "cuda" if torch.cuda.is_available() else "cpu"

# 데이터 읽기 (0~1 정규화, CNN용으로 (N, 1, 28, 28) 모양 유지)
train = datasets.MNIST("./data", train=True, download=True)
test = datasets.MNIST("./data", train=False, download=True)
x_train, t_train = (train.data.unsqueeze(1).float() / 255).to(device), train.targets.to(device)
x_test, t_test = (test.data.unsqueeze(1).float() / 255).to(device), test.targets.to(device)

# CNN: (합성곱 -> ReLU -> 풀링) x 3 -> 완전연결
model = nn.Sequential(
    nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # 1x28x28 -> 16x14x14
    nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # 16x14x14 -> 32x7x7
    nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # 32x7x7 -> 64x3x3
    nn.Flatten(),                                                 # 64*3*3 = 576
    nn.Linear(64 * 3 * 3, 10),
).to(device)
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

# 정확도 (메모리 절약을 위해 1000개씩 나눠서 계산)
def accuracy(x, t):
    with torch.no_grad():
        correct = sum((model(x[i:i+1000]).argmax(1) == t[i:i+1000]).sum().item()
                      for i in range(0, len(x), 1000))
    return correct / len(x)

# 학습
for i in range(3000):
    idx = torch.randint(0, 60000, (100,), device=device)   # 미니배치 100개
    loss = loss_fn(model(x_train[idx]), t_train[idx])

    optimizer.zero_grad()
    loss.backward()                                         # 오차역전파
    optimizer.step()                                        # 가중치 갱신

    if i % 500 == 0 or i == 2999:
        print(f"{i:5d}  loss {loss.item():.4f} train {accuracy(x_train, t_train):.4f}  test {accuracy(x_test, t_test):.4f}")

# 틀린 테스트 데이터 찾기
with torch.no_grad():
    pred = torch.cat([model(x_test[i:i+1000]).argmax(1) for i in range(0, len(x_test), 1000)])
wrong = (pred != t_test).nonzero().squeeze(1).cpu()   # 틀린 데이터의 번호
print(f"틀린 개수: {len(wrong)} / {len(x_test)}")

# 틀린 이미지 전체 보여주기 (정답 / 예측)
import math
import matplotlib.pyplot as plt
cols = 10                                   # 한 줄에 10개
rows = math.ceil(len(wrong) / cols)         # 틀린 개수에 맞춰 줄 수 결정
plt.figure(figsize=(cols * 1.2, rows * 1.4))
for n, i in enumerate(wrong):
    plt.subplot(rows, cols, n + 1)
    plt.imshow(x_test[i, 0].cpu(), cmap="gray")
    plt.title(f"#{i}  T:{t_test[i].item()} P:{pred[i].item()}", fontsize=9)
    plt.axis("off")
plt.tight_layout()
plt.savefig("wrong.png")   # 이미지 파일로도 저장
plt.show()
print(device)