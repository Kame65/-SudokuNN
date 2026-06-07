import numpy as np
import pandas as pd
import matplotlib.pylab as plt
import sys, os
sys.path.append(os.pardir)
from common.layers import *
from common.optimizers import * 
import ThreeLayerNet4

input_size = 2997
output_size = 729
hidden_size = 1024
Net = ThreeLayerNet4.ThreeLayerNet(input_size , hidden_size, output_size)
optimizer = Momentum(lr = 0.01)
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
        if mask[i] == 0:
            if solve[i] == ans[i]:
                trueCnt += 1
            cnt += 1
    return trueCnt / cnt * 100
batch_size = 100

loop = 8000

train_size = batch_size * loop # 80万個
df = pd.read_csv("Dataset/train.csv", header=None, dtype = str)
df = df.sample(n=train_size, random_state=0)

qs_train = df[0].values
ss_train = df[1].values

print(qs_train[0])
print(ss_train[0])



losses = []



for l in range(loop):
    mask = np.zeros((batch_size, 81))
    x_batch = np.zeros((batch_size, input_size))
    t_batch = np.zeros((batch_size, output_size))
    for batch in range(batch_size):

        for i in range (81):
            qs = qs_train[l * batch_size + batch]
            q = int(qs[i])
            ss = ss_train[l * batch_size + batch]
            s = int(ss[i])
            x_batch[batch, i * 37 + q] = 1 #iマス目の最初のindexがi * 37
            t_batch[batch, (i * 9 + s) - 1] = 1

            rowNum = i // 9
            colNum = i % 9
            bloNum = (rowNum // 3) * 3 + (colNum // 3)
            row_exist = np.zeros(9)
            col_exist = np.zeros(9)
            blo_exist = np.zeros(9)
            for j in range(9):
                rq = int(qs[rowNum*9 + j])
                if rq != 0:
                    row_exist[rq-1] = 1

                cq = int(qs[colNum + 9*j])
                if cq != 0:
                    col_exist[cq-1] = 1
                
                br = bloNum // 3 * 3
                bc = bloNum % 3 * 3
                bq = int(qs[(br + j//3)*9 + (bc + j%3)])
                if bq != 0:
                    blo_exist[bq-1] = 1

            x_batch[batch, i*37 + 10 : i*37 + 19] = row_exist
            x_batch[batch, i*37 + 19 : i*37 + 28] = col_exist
            x_batch[batch, i*37 + 28 : i*37 + 37] = blo_exist

            if(q != 0):
                mask[batch, i] = 1
                continue
        #batchの作成完了

    grads = Net.gradient(x_batch, t_batch, mask)
    optimizer.update(Net.params, grads)
    loss = Net.loss(x_batch, t_batch, mask)
    losses.append(loss)
    print(loss)



test_size = 10000#1万個
df = pd.read_csv("Dataset/test.csv", header=None, dtype = str)
df = df.sample(n=test_size, random_state=0)

qs_test = df[0].values
ss_test = df[1].values



truePercents = []
for loop in range(test_size):
    x_test_batch = np.zeros((1, input_size))
    t_test_batch = np.zeros((1, output_size))
    mask = np.zeros((1, 81))
    for i in range (81):
        q = int(qs_test[loop][i])
        s = int(ss_test[loop][i])
        x_test_batch[0, i * 37 + q] = 1
        t_test_batch[0, (i * 9 + s) - 1] = 1
        rowNum = i // 9
        colNum = i % 9
        bloNum = (rowNum // 3) * 3 + (colNum // 3)
        for j in range(9):
            row_q = int(qs_test[loop][rowNum * 9 + j])
            col_q = int(qs_test[loop][colNum + 9 * j])
            br = (bloNum // 3) * 3
            bc = (bloNum % 3) * 3
            blo_q = int(qs_test[loop][(br + j // 3) * 9 + (bc + j % 3)])
            if(row_q != 0):
                x_test_batch[0, i * 37 + 10 + row_q - 1] = 1
            if(col_q != 0):
                x_test_batch[0, i * 37 + 19 + col_q - 1] = 1
            if(blo_q != 0):
                x_test_batch[0, i * 37 + 28 + blo_q - 1] = 1

        if(q != 0):
            mask[0,i] = 1

    pred = Net.predict(x_test_batch)
    board_pred = decode_board(pred[0], qs_test[0], mask)
    board_ans = decode_board(t_test_batch[0], qs_test[loop], mask)
    tp = TruePercent(board_pred, board_ans, mask[0])
    truePercents.append(tp)

mean_tp = np.mean(truePercents)
print("Average TruePercent:", mean_tp)
plt.plot(losses)
plt.show()
