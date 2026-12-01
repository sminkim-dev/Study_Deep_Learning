# coding: utf-8
import sys, os
sys.path.append(os.pardir)  # 부모 디렉터리의 파일을 가져올 수 있도록 설정
import numpy as np
from dataset.mnist import load_mnist
from two_layer_net import TwoLayerNet
import time

# 데이터 읽기
(x_train, t_train), (x_test, t_test) = load_mnist(normalize=True, one_hot_label=True)

network = TwoLayerNet(input_size=784, hidden_size=50, output_size=10)

x_batch = x_train[:3]
t_batch = t_train[:3]

start = time.time()
#for i in range(10):
grad_numerical = network.numerical_gradient(x_batch, t_batch)
print('grad_numerical time:',time.time()-start)

start = time.time()
#for i in range(10):
grad_backprop = network.gradient(x_batch, t_batch)
print('grad_backprop time:',time.time()-start)

# 각 가중치의 절대 오차의 평균을 구한다.
for key in grad_numerical.keys():
    diff = np.average( np.abs(grad_backprop[key] - grad_numerical[key]) )
    #print(key + ":" + str(diff))
    print(key + ":" + np.format_float_positional(diff))
