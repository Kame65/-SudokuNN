import numpy as np
import pandas as pd
import matplotlib.pylab as plt
import sys, os
sys.path.append(os.pardir)
from common.layers import *
from common.optimizers import * 
import ThreeLayerNet


Net = ThreeLayerNet.ThreeLayerNet(810, 512, 729)
optimizer = Momentum(lr = 0.001)


def decode_board(y, x_board, mask):
    y = y.reshape(81, 9)
    y = np.argmax(y, axis=1)+ 1
    for i in range(81): 
        if(mask[i] == 1):
            y[i] = x_board[i]
    return  y

def decode_board_prob(y):
    y = y.reshape(81, 10)
    return np.argmax(y, axis=1)

def TruePercent(solve, ans, mask):
    trueCnt = 0
    cnt = 0
    for i in range(81):
        if(mask[i] == 0):
            if(solve[i] == ans[i]):
                trueCnt += 1
            cnt += 1
    return trueCnt / cnt * 100

df = pd.read_csv("Dataset/train.csv", header=None, dtype = str)
df = df.sample(n=80000, random_state=0)#80000

qs_train = df[0].values
ss_train = df[1].values

print(qs_train[0])
print(ss_train[0])

batch_size = 100

loop = 800

losses = []



for l in range(loop):
    mask = np.zeros((batch_size, 81))
    x_batch = np.zeros((batch_size, 810))
    t_batch = np.zeros((batch_size, 729))
    for batch in range(batch_size):

        for i in range (81):
            q = int(qs_train[l * batch_size + batch][i])
            s = int(ss_train[l * batch_size + batch][i])
            x_batch[batch, i * 10 + q] = 1
            t_batch[batch, (i * 9 + s) - 1] = 1
            if(q != 0):
                mask[batch, i] = 1
        #batchの作成完了

    grads = Net.gradient(x_batch, t_batch, mask)
    optimizer.update(Net.params, grads)
    loss = Net.loss(x_batch, t_batch, mask)
    losses.append(loss)

    print(loss)



df = pd.read_csv("Dataset/train.csv", header=None, dtype = str)
df = df.sample(n=batch_size, random_state=0)#80000

qs_test = df[0].values
ss_test = df[1].values

truePercents = []

test_batch_size = 100
for batch in range(test_batch_size):
    x_test_batch = np.zeros((batch_size, 810))
    t_test_batch = np.zeros((batch_size, 729))
    mask = np.zeros((batch_size, 81))
    for i in range (81):
        q = int(qs_test[batch][i])
        s = int(ss_test[batch][i])
        x_test_batch[batch, i * 10 + q] = 1
        t_test_batch[batch, (i * 9 + s) - 1] = 1
        if(q != 0):
            mask[batch,i] = 1

# print(x_test.shape)
    pred = Net.predict(x_test_batch)
    board_pred = decode_board(pred[batch], qs_test[batch], mask[batch])
    board_ans = decode_board(t_test_batch[batch], qs_test[batch], mask[batch])
    tp = TruePercent(board_pred, board_ans, mask[batch])
    truePercents.append(tp)

    

# print(Net.predict(x_test))
# print(board_prob)
# print(board_predict)
# print(board_ans)

# print(TruePercent(board_predict, board_ans, mask))

plt.plot(losses)
plt.show()

mean_tp = np.mean(truePercents)
print("Average TruePercent:", mean_tp)