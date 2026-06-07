import numpy as np
import pandas as pd
import matplotlib.pylab as plt
import sys, os
sys.path.append(os.pardir)
from common.layers import *
from common.optimizers import * 
import ThreeLayerNet2

input_size = 2997
output_size = 729
hidden_size = 512
Net = ThreeLayerNet2.ThreeLayerNet(input_size , hidden_size, output_size)
optimizer = Momentum(lr = 0.001)
#Codes1から

def decode_board(predict, qs, mask):
    pred = predict.reshape(81, 9)
    out = np.argmax(pred, axis=1) + 1
    for i in range(81):
        if mask[0, i] == 1:
            out[i] = int(qs[i])
    return out


def TruePercent(solve, ans, mask):
    trueCnt = 0
    cnt = 0
    for i in range(81):
        if(mask[0, i] == 0):
            if(solve[i] == ans[i]):
                trueCnt += 1
            cnt += 1

df = pd.read_csv("Dataset/test.csv", header=None, dtype = str)
df = df.sample(n=80000, random_state=0)#80000

qs_train = df[0].values
ss_train = df[1].values

print(qs_train[0])
print(ss_train[0])

batch_size = 100

loop = 400

losses = []



for l in range(loop):
    mask = np.zeros((batch_size, 81))
    x_batch = np.zeros((batch_size, input_size))
    t_batch = np.zeros((batch_size, output_size))
    for batch in range(batch_size):

        for i in range (81):
            q = int(qs_train[l * batch_size + batch][i])
            s = int(ss_train[l * batch_size + batch][i])
            x_batch[batch, i * 37 + q] = 1 #iマス目の最初のindexがi * 37
            t_batch[batch, (i * 9 + s) - 1] = 1

            rowNum = i // 9
            colNum = i % 9
            bloNum = (rowNum // 3) * 3 + (colNum // 3)
            for j in range(9):
                row_q = int(qs_train[l * batch_size + batch][rowNum * 9 + j])
                col_q = int(qs_train[l * batch_size + batch][colNum + 9 * j])
                br = (bloNum // 3) * 3
                bc = (bloNum % 3) * 3
                blo_q = int(qs_train[l * batch_size + batch][(br + j // 3) * 9 + (bc + j % 3)])
                if(row_q != 0):
                    x_batch[batch, i * 37 + 10 + row_q - 1] = 1
                if(col_q != 0):
                    x_batch[batch, i * 37 + 19 + col_q - 1] = 1
                if(blo_q != 0):
                    x_batch[batch, i * 37 + 28 + blo_q - 1] = 1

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


test_batch_size = 1
for batch in range(test_batch_size):
    x_test_batch = np.zeros((test_batch_size, input_size))
    t_test_batch = np.zeros((test_batch_size, output_size))
    mask = np.zeros((1, 81))
    for i in range (81):
        q = int(qs_test[batch][i])
        s = int(ss_test[batch][i])
        x_test_batch[batch, i * 37 + q] = 1
        t_test_batch[batch, (i * 9 + s) - 1] = 1
        rowNum = i // 9
        colNum = i % 9
        bloNum = (rowNum // 3) * 3 + (colNum // 3)
        for j in range(9):
            row_q = int(qs_test[batch][rowNum * 9 + j])
            col_q = int(qs_test[batch][colNum + 9 * j])
            br = (bloNum // 3) * 3
            bc = (bloNum % 3) * 3
            blo_q = int(qs_test[batch][(br + j // 3) * 9 + (bc + j % 3)])
            if(row_q != 0):
                x_test_batch[batch, i * 37 + 10 + row_q - 1] = 1
            if(col_q != 0):
                x_test_batch[batch, i * 37 + 19 + col_q - 1] = 1
            if(blo_q != 0):
                x_test_batch[batch, i * 37 + 28 + blo_q - 1] = 1

        if(q != 0):
            mask[batch,i] = 1

# print(x_test.shape)
board_prob = qs_test[0]
board_predict = decode_board(Net.predict(x_test_batch), board_prob, mask)
board_ans = decode_board(t_test_batch, board_prob, mask)

# print(Net.predict(x_test))
print(board_prob)
print(board_predict)
print(board_ans)
print(TruePercent(board_predict, board_ans, mask))

plt.plot(losses)
plt.show()
