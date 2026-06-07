import numpy as np
import pandas as pd
import matplotlib.pylab as plt
import sys, os
sys.path.append(os.pardir)
from common.layers import *
from common.optimizers import * 
from SimpleSudokuCNN import SudokuCNN


def str_to_board(str):
    board = np.array([int(c) for c in str])#数字の文字列に変換
    board = board.reshape(9, 9)
    return board

def board_to_onehot(board):
    height = 9
    width = 9
    channel = 9
    onehot = np.zeros((height, width, channel))
    for w in range(height):
        for h in range (width):
            c = board[w, h]
            if(c != 0):
                onehot[w, h, c - 1] = 1

    onehot = onehot.transpose(2, 0, 1)#(H,W,C) -> (C,H,W)の形に
    return onehot

#mask = 1のみ学習
def create_mask(problem_board):
    mask = (problem_board == 0).astype(np.float32)
    return mask.reshape(1,9,9)  # (1,H,W)

def make_sample(str_x, str_t):
    board_x = str_to_board(str_x)
    board_t = str_to_board(str_t)
    x = board_to_onehot(board_x)
    t = board_to_onehot(board_t)
    mask = create_mask(board_x)
    return x, t, mask

def make_batch(batch_x, batch_t):

    x_batch = np.eye(9)[batch_x - 1]
    t_batch = np.eye(9)[batch_t - 1]

    x_batch[batch_x == 0] = 0

    x_batch = x_batch.transpose(0,3,1,2).astype(np.float32)
    t_batch = t_batch.transpose(0,3,1,2).astype(np.float32)

    mask = (batch_x == 0).astype(np.float32)
    mask_batch = mask[:, np.newaxis, :, :]

    return x_batch, t_batch, mask_batch







network = SudokuCNN()
optimizer = Adam(lr=0.001)

epochs = 10
batch_size = 64

df = pd.read_csv("Dataset/train.csv", header=None, dtype=str)

problems = np.array([[int(c) for c in s] for s in df[0].values])
answers  = np.array([[int(c) for c in s] for s in df[1].values])

problems = problems.reshape(-1, 9, 9)
answers  = answers.reshape(-1, 9, 9)
problems =  problems[:5000]
answers = answers[:5000]


data_size = len(problems)
steps_per_epoch = data_size // batch_size

losses = []
accs = []
print("READY")

for epoch in range(epochs):

    # 毎epochシャッフル
    perm = np.random.permutation(data_size)
    problems = problems[perm]
    answers = answers[perm]

    for step in range(steps_per_epoch):

        batch_start = step * batch_size
        batch_end = batch_start + batch_size

        x_batch, t_batch, mask_batch = make_batch(
            problems[batch_start:batch_end],
            answers[batch_start:batch_end]
        )

        grads = network.gradient(x_batch, t_batch, mask_batch)
        optimizer.update(network.params, grads)

    # ===== epochごとに評価 =====
    loss = network.loss(x_batch, t_batch, mask_batch)

    y = network.predict(x_batch)
    y = y.transpose(0,2,3,1).reshape(-1, 9)
    y = np.argmax(y, axis=1)

    t = t_batch.transpose(0,2,3,1).reshape(-1, 9)
    t = np.argmax(t, axis=1)

    mask = mask_batch.reshape(-1)

    acc = np.sum((y == t) * mask) / np.sum(mask)

    losses.append(loss)
    accs.append(acc)

    print("epoch:", epoch, "loss:", loss, "acc:", acc)


plt.plot(losses)
plt.plot(accs)
plt.show()