import numpy as np
import matplotlib.pyplot as plt

def numerical_gradient(f, x):
    h = 1e-4
    shape = x.shape
    size = x.size
    x0 = x.reshape(size) # x0は、1次元に並べ替えた配列
    grad = np.zeros_like(x0)
    for idx in range(size):
        tmp_val = x0[idx]
        x0[idx] = tmp_val + h # 要素をちょっと増加
        fxh1 = f(x) # 計算するときは、多次元配列
        x0[idx] = tmp_val - h # 要素をちょっと減少
        fxh2 = f(x) # 計算するときは、多次元配列
        grad[idx] = (fxh1 - fxh2) / (2 * h) # 傾き計算
        x0[idx] = tmp_val
    return grad.reshape(shape)



def gradient_descent(f, init_x, lr = 0.01, step_num = 100):
    x = init_x # これは配列なことに注意
    for i in range(step_num):
        grad = numerical_gradient(f, x) # 偏微分も配列
        x -= lr * grad # そして、学習
    return x