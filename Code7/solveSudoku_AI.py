import numpy as np
import pandas as pd
import matplotlib.pylab as plt
import sys, os
sys.path.append(os.pardir)

from common.functions import *
from collections import OrderedDict
from common.layers import *
from common.optimizers import *


class SudokuNN:

    def __init__(self, weight_init_std=0.04):

        input_size = 810 + 81
        hidden_size = 256
        output_size = 9

        self.params = {}

        self.params['W1'] = weight_init_std * np.random.randn(input_size, hidden_size)
        self.params['b1'] = np.zeros(hidden_size)

        self.params['W2'] = weight_init_std * np.random.randn(hidden_size, hidden_size)
        self.params['b2'] = np.zeros(hidden_size)

        self.params['W3'] = weight_init_std * np.random.randn(hidden_size, output_size)
        self.params['b3'] = np.zeros(output_size)

        self.layers = OrderedDict()

        self.layers['Affine1'] = Affine(self.params['W1'], self.params['b1'])
        self.layers['Relu1'] = Relu()

        self.layers['Affine2'] = Affine(self.params['W2'], self.params['b2'])
        self.layers['Relu2'] = Relu()

        self.layers['Affine3'] = Affine(self.params['W3'], self.params['b3'])

    def predict(self, x):

        for layer in self.layers.values():
            x = layer.forward(x)

        return x

    def loss(self, x, t):

        y = self.predict(x)

        return softmax_loss(y, t)

    def accuracy(self, x, t):

        y = self.predict(x)

        y = np.argmax(y, axis=1)
        t = np.argmax(t, axis=1)

        return np.mean(y == t)

    def gradient(self, x, t):

        batch_size = x.shape[0]

        # forward
        y = self.predict(x)

        # softmax
        y = softmax(y)

        # backward開始
        dout = (y - t) / batch_size

        layers = list(self.layers.values())
        layers.reverse()

        for layer in layers:
            dout = layer.backward(dout)

        grads = {
            'W1': self.layers['Affine1'].dW,
            'b1': self.layers['Affine1'].db,
            'W2': self.layers['Affine2'].dW,
            'b2': self.layers['Affine2'].db,
            'W3': self.layers['Affine3'].dW,
            'b3': self.layers['Affine3'].db,
        }

        return grads


# ============================================================

def make_batch(batch_x, batch_t):

    xs = []
    ts = []

    batch_size = batch_x.shape[0]

    for i in range(batch_size):

        board = batch_x[i]
        answer = batch_t[i]

        # 空マス取得
        zeros = np.argwhere(board == 0)

        # ランダムに1マス選択
        y, x = zeros[np.random.randint(len(zeros))]

        # ===== board onehot =====
        board_onehot = np.eye(10)[board]
        board_onehot = board_onehot.reshape(-1)

        # ===== position =====
        pos = np.zeros(81)
        pos[y * 9 + x] = 1

        # ===== input =====
        inp = np.concatenate([board_onehot, pos])

        # ===== target =====
        num = answer[y, x]

        target = np.eye(9)[num - 1]

        xs.append(inp)
        ts.append(target)

    return np.array(xs), np.array(ts)


# ============================================================

if __name__ == "__main__":

    network = SudokuNN()

    optimizer = Adam(lr=0.001)

    EPOCH_SIZE = 10#同じデータを何回学習させるか
    BATCH_SIZE = 80
    DATA_FILE_SIZE = 80000

    df = pd.read_csv(
        "Dataset/train3.csv",
        header=None,
        dtype=str
    )

    problems = np.array([
        [int(c) for c in s]
        for s in df[0].values
    ])

    answers = np.array([
        [int(c) for c in s]
        for s in df[1].values
    ])

    problems = problems.reshape(-1, 9, 9)
    answers = answers.reshape(-1, 9, 9)
    # print(problems.size)

    problems = problems[:DATA_FILE_SIZE]
    answers = answers[:DATA_FILE_SIZE]

    data_size = len(problems)

    steps_per_epoch = data_size // BATCH_SIZE

    losses = []
    accs = []

    print("READY")

    for epoch in range(EPOCH_SIZE):

        perm = np.random.permutation(data_size)

        problems = problems[perm]
        answers = answers[perm]

        for step in range(steps_per_epoch):

            batch_start = step * BATCH_SIZE
            batch_end = batch_start + BATCH_SIZE

            x_batch, t_batch = make_batch(
                problems[batch_start:batch_end],
                answers[batch_start:batch_end]
            )

            grads = network.gradient(x_batch, t_batch)

            optimizer.update(network.params, grads)

        # ===== evaluation =====

        loss = network.loss(x_batch, t_batch)

        acc = network.accuracy(x_batch, t_batch)

        losses.append(loss)
        accs.append(acc)

        print(
            "epoch:",
            epoch,
            "loss:",
            loss,
            "acc:",
            acc
        )
        # print(np.mean(network.params['W1']))

    plt.plot(losses, label="loss")
    plt.plot(accs, label="accuracy")

    plt.legend()

    plt.show()