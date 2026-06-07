import numpy as np
import pandas as pd
import matplotlib.pylab as plt
import sys, os
sys.path.append(os.pardir)

sys.path.append(os.pardir)
from common.functions import *
from common.gradient import numerical_gradient
from collections import OrderedDict
from common.layers import *
from common.optimizers import * 
base_dir = os.path.dirname(os.path.abspath(__file__))

#inputsize = (N, 9, 9, 9)
# ->(batchSize(1~9の数字について), channelSize, channelWidth, channelHeight)

class SudokuNN:
    
    def __init__(self, weight_init_std = 0.01):
        input_size = 891
        hidden_size = 500
        output_size = 9
        self.params = {}#map型w1というkeyにランダムな値を入れるなど
        self.params['W1'] = weight_init_std * np.random.randn(input_size, hidden_size)#
        self.params['b1'] = np.zeros(hidden_size)
        self.params['W2'] = weight_init_std * np.random.randn(hidden_size, hidden_size)
        self.params['b2'] = np.zeros(hidden_size)
        self.params['W3'] = weight_init_std * np.random.randn(hidden_size, output_size)
        self.params['b3'] = np.zeros(output_size)

        # generate layers
        self.layers = OrderedDict()
        self.layers['Affine1'] = Affine(self.params['W1'], self.params['b1'])
        self.layers['Relu1'] = Relu()
        # self.layers['Relu1'] = Sigmoid()
        self.layers['Affine2'] = Affine(self.params['W2'], self.params['b2'])
        self.layers['Relu2'] = Relu()
        self.layers['Affine3'] = Affine(self.params['W3'], self.params['b3'])

        # self.lastLayer = SoftmaxWithLoss()

    def predict(self, x):
        for layer in self.layers.values():
            x = layer.forward(x)#xの入力に対してAffine->Relu->Affineの順(OrderedDictのため)で操作を行う
        return x

    def loss(self, x, t):
        y = self.predict(x) # (batch, 9)
        return softmax_loss(y, t)


    def accuracy(self, x, t):#一致率の確認
        y = self.predict(x)
        
        # yをonehot化してindexを取ってくる
        y_arg = np.argmax(y, axis=1)
        t_arg = np.argmax(t, axis=1)
        # 一致している要素のみ1のbatch_sizeの配列
        correct = (y_arg == t_arg)
        # 一致率の平均を取る
        return np.mean(correct)
    
    def load_weights(self, file_name):

        data = np.load(file_name)

        self.params['W1'] = data['W1']
        self.params['b1'] = data['b1']

        self.params['W2'] = data['W2']
        self.params['b2'] = data['b2']

        self.params['W3'] = data['W3']
        self.params['b3'] = data['b3']

        # Layer側にも反映
        self.layers['Affine1'].W = self.params['W1']
        self.layers['Affine1'].b = self.params['b1']

        self.layers['Affine2'].W = self.params['W2']
        self.layers['Affine2'].b = self.params['b2']

        self.layers['Affine3'].W = self.params['W3']
        self.layers['Affine3'].b = self.params['b3']


    
    def gradient(self, x, t):

        y = self.predict(x)

        batch_size = x.shape[0]

        y = softmax(y)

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

#============================================================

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

# def make_batch(batch_x, batch_t):
#     #0~9をonehot
#     x_batch = np.eye(10)[batch_x]
#     #1~9をindexにしてonehot
#     t_batch = np.eye(10)[batch_t]
#     return x_batch, t_batch

def get_candidates(board, y, x):
    if board[y, x] != 0:
        return []

    used = set()

    # 行
    used.update(board[y, :])

    # 列
    used.update(board[:, x])

    # ブロック
    by = (y // 3) * 3
    bx = (x // 3) * 3

    used.update(
        board[by:by+3, bx:bx+3].flatten()
    )
    candidates = []
    for n in range(1, 10):
        if n not in used:
            candidates.append(n)

    return candidates

def find_easiest_cell(board):

    zeros = np.argwhere(board == 0)

    best_y = None
    best_x = None

    best_count = 10

    for y, x in zeros:

        cand = get_candidates(board, y, x)

        if len(cand) < best_count:

            best_count = len(cand)
            best_y = y
            best_x = x

    return best_y, best_x



def make_batch(batch_x, batch_t):

    xs = []
    ts = []

    for i in range(len(batch_x)):

        board = batch_x[i]
        answer = batch_t[i]

        zeros = np.argwhere(board == 0)

        for y, x in zeros:

            board_onehot = np.eye(10)[board].reshape(-1)

            pos = np.zeros(81)
            pos[y * 9 + x] = 1

            inp = np.concatenate([board_onehot, pos])

            num = answer[y, x]

            target = np.eye(9)[num - 1]

            xs.append(inp)
            ts.append(target)

    return np.array(xs), np.array(ts)



if __name__ == "__main__":
    network = SudokuNN()#networkの作成
    weight_path = os.path.join(base_dir, "sudoku_weights.npz")
    network.load_weights(weight_path)
    optimizer = Adam(lr=0.0001)#Adm関数とlrの大きさで重みの修正を行う
    EPOTCH_SIZE = 5 # 同じデータを何回学習するか
    BATCH_SIZE = 32

    #data file, batchの作成
    df = pd.read_csv("Dataset/train2.csv", header=None, dtype=str)#train: 10^6*4/5, tarin2: 10^4*4/5のデータ

    problems = np.array([[int(c) for c in s] for s in df[0].values])
    answers  = np.array([[int(c) for c in s] for s in df[1].values])

    #9 * 9の行列n個に変換
    problems = problems.reshape(-1, 9, 9)#n*81 -> n * 9 * 9
    answers  = answers.reshape(-1, 9, 9) #n * 81 -> n * 9 * 9
    #先頭から5000この要素を取り出す
    problems =  problems[10000:15000]
    answers  =   answers[10000:15000]

    #問題数
    data_size = len(problems)
    # epoch数
    steps_per_epoch = data_size // BATCH_SIZE

    losses = []
    accs = []
    print("READY")

    for epoch in range(EPOTCH_SIZE):
        # 毎epochシャッフル->過学習を防ぐ
        perm = np.random.permutation(data_size)#indexの順番をランダム化した配列を返す
        problems = problems[perm]
        answers = answers[perm]
        
        for step in range(steps_per_epoch):

            batch_start = step * BATCH_SIZE
            batch_end = batch_start + BATCH_SIZE

            x_batch, t_batch = make_batch(
                problems[batch_start:batch_end],
                answers[batch_start:batch_end]
            )
            # x_batch(b, 9, 9) -> 

            grads = network.gradient(x_batch, t_batch)
            optimizer.update(network.params, grads)

        # ===== epochごとに評価 =====
        loss = network.loss(x_batch, t_batch)

        pred = network.predict(x_batch)

        y = np.argmax(pred, axis=1)

        t = np.argmax(t_batch, axis=1)

        acc = np.mean(y == t)
        # y = np.argmax(y, axis=1)

        # t = t_batch.transpose(0,2,3,1).reshape(-1, 9)
        # t = np.argmax(t, axis=1)


        # acc = np.sum((y == t))

        losses.append(loss)
        accs.append(acc)

        print("epoch:", epoch, "loss:", loss, "acc:", acc)
    save_path = os.path.join(base_dir, "sudoku_weights2.npz")
    np.savez(
    save_path,
    W1=network.params['W1'],
    b1=network.params['b1'],
    W2=network.params['W2'],
    b2=network.params['b2'],
    W3=network.params['W3'],
    b3=network.params['b3']
    )
    

    print("weights saved")

    plt.plot(losses)
    plt.plot(accs)
    plt.show()
