import numpy as np
import pandas as pd
import matplotlib.pylab as plt
import sys, os
sys.path.append(os.pardir)
from dataset.mnist import load_mnist
from common.layers import *
from common.optimizers import * 
import ThreeLayerNet


Net = ThreeLayerNet.ThreeLayerNet(810, 512, 729)


optimizer = Momentum(lr = 0.001)


def percentage(solve, ans, mask):
    trueCnt = 0
    cnt = 0
    for i in range(81):
        if(mask[i] == 0):
            cnt += 1
            if(solve[i] == ans[i]):
                trueCnt += 1
    return trueCnt / cnt * 100

def decode_board_prob(y):
    y = y.reshape(81, 10)
    return np.argmax(y, axis=1)
def decode_board(y, qs):
    y = y.reshape(81, 9)
    out = np.argmax(y, axis=1) + 1
    for i in range(81):
        if qs[i] != '0':
            out[i] = int(qs[i])
    return out

batch_size = 100

loop = 800

df = pd.read_csv("Dataset/train.csv", header=None, dtype = str)
df = df.sample(n=batch_size * loop, random_state=0)#80000

qs_train = df[0].values
ss_train = df[1].values

print(qs_train[0])
print(ss_train[0])



losses = []


for l in range(loop):

    x_batch = np.zeros((batch_size, 810))
    t_batch = np.zeros((batch_size, 729))
    for batch in range(batch_size):

        for i in range (81):
            q = int(qs_train[l * batch_size + batch][i])
            s = int(ss_train[l * batch_size + batch][i])
            x_batch[batch, i * 10 + q] = 1
            t_batch[batch, (i * 9 + s) - 1] = 1


        #batchの作成完了

    grads = Net.gradient(x_batch, t_batch)
    optimizer.update(Net.params, grads)
    loss = Net.loss(x_batch, t_batch)
    losses.append(loss)
    print(loss)


test_size = 10000
df = pd.read_csv("Dataset/test.csv", header=None, dtype = str)
df = df.sample(n=test_size, random_state=0)#80000

qs_test = df[0].values
ss_test = df[1].values

truePercentsNonMask = []
truePercentsMask = []

nonMask = np.zeros((1, 81))
for loop in range(test_size):
    x_test = np.zeros((1, 810))
    t_test = np.zeros((1, 729))
    mask = np.zeros((1, 81))

    for i in range(81):
        q = int(qs_test[loop][i])
        s = int(ss_test[loop][i])
        x_test[0, i * 10 + q] = 1
        t_test[0, (i * 9 + s) - 1] = 1
        if(q != 0):
            mask[0, i] = 1

    pred = Net.predict(x_test)
    board_pred = decode_board(pred[0], qs_test[loop])
    board_ans  = decode_board(t_test[0], qs_test[loop])
    tpMask = percentage(board_pred, board_ans, mask[0])
    truePercentsMask.append(tpMask)
    tpNonmask = percentage(board_pred, board_ans, nonMask[0])
    truePercentsNonMask.append(tpNonmask)


# print(Net.predict(x_test))
# print(board_prob)
# print(board_predict)
# print(board_ans)
# print(percentage(board_predict, board_ans))

meanTpMask = np.mean(truePercentsMask)
meanTpNonMask = np.mean(truePercentsNonMask) 
print("Average TruePercentMask:", meanTpMask)
print("Average TruePercentNonMask:", meanTpNonMask)
plt.plot(losses)
plt.show()
