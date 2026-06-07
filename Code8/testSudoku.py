
import numpy as np
import pandas as pd
import matplotlib.pylab as plt
import sys, os
from solveSudoku8 import SudokuNN
sys.path.append(os.pardir)
from common.functions import *
from common.gradient import numerical_gradient
from collections import OrderedDict
from common.layers import *
from common.optimizers import *
base_dir = os.path.dirname(os.path.abspath(__file__))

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


def make_input(board, y, x):

    board_onehot = np.eye(10)[board]
    board_onehot = board_onehot.reshape(-1)

    pos = np.zeros(81)
    pos[y * 9 + x] = 1

    return np.concatenate([board_onehot, pos])

def predict_cell(network, board, y, x):

    inp = make_input(board, y, x)

    inp = inp.reshape(1, -1)

    score = network.predict(inp)

    pred = np.argmax(score)

    return pred + 1


def str_to_board(s):

    arr = np.array([int(c) for c in s])

    return arr.reshape(9, 9)



def solve_board(network, board):

    board = board.copy()

    while np.any(board == 0):

        y, x = find_easiest_cell(board)

        num = predict_cell(network, board, y, x)

        board[y, x] = num

    return board

if __name__ == "__main__":

    network = SudokuNN()
    weight_path = os.path.join(base_dir, "sudoku_weights.npz")
    network.load_weights(weight_path)

    df = pd.read_csv("Dataset/test3.csv", header=None, dtype=str)#train: 10^6*4/5, tarin2: 10^4*4/5のデータ
    # problems = np.array([[int(c) for c in s] for s in df[0].values])
    # answers  = np.array([[int(c) for c in s] for s in df[1].values])
    total_cells = 0
    correct_cells = 0
    solved_count = 0
    problemNum = 1000
    for i in range(problemNum):

        problem = str_to_board(df.iloc[i, 0])
        answer  = str_to_board(df.iloc[i, 1])

        pred = solve_board(network, problem)

        mask = (problem == 0)  # 空マスだけ

        correct_cells += np.sum(pred[mask] == answer[mask])
        total_cells += np.sum(mask)
        if np.array_equal(pred, answer):
            solved_count += 1

    cell_acc = correct_cells / total_cells
    solve_acc = solved_count / problemNum

    print("Cell Accuracy =", cell_acc)
    print("Puzzle Accuracy =", solve_acc)

    # for i in range(3):

    #     problem = str_to_board(df.iloc[i, 0])
    #     answer = str_to_board(df.iloc[i, 1])
        

    #     pred = solve_board(network, problem)

    #     print("==========")
    #     print("problem")
    #     print(problem)

    #     print("Predict")
    #     print(pred)

    #     print("Answer")
    #     print(answer)

    prob = np.array([[3, 0, 4, 5, 6, 0, 9, 0, 0], 
            [1, 8, 5, 0, 0, 9, 7, 0, 0],
            [0, 0, 0, 0, 7, 8, 4, 1, 5],
            [0, 2, 0, 0, 1, 0, 0, 4, 9],
            [0, 4, 9, 0, 5, 0, 0, 0, 0],
            [0, 0, 1, 9, 8, 0, 6, 7, 0],
            [4, 9, 0, 0, 3, 0, 0, 0, 7],
            [0, 1, 8, 7, 4, 5, 0, 0, 6], 
            [0, 0, 0, 0, 0, 0, 0, 8, 0]])
    ans = pred = solve_board(network, prob)

    print(ans)
    