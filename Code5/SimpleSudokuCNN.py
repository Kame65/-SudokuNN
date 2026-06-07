import sys, os
sys.path.append(os.pardir)
from common.functions import *
from common.gradient import numerical_gradient
from collections import OrderedDict
from common.layers import *


#inputsize = (N, 9, 9, 9)
# ->(batchSize(1~9の数字について), channelSize, channelWidth, channelHeight)

class SudokuCNN:
    def __init__(self):

        self.params = {}#map型w1というkeyにランダムな値を入れるなど

        C = 9 # chanel数
        filter_size = 3 #3*3の範囲で探索を行う
        pad = 1 #周り1ますを0で埋める
        stride = 1 #1マスずつフィルターをずらす
        #フィルターは3*3でその積から特徴を得る...フィルターの中身は自動で作る
        filter_num1 = 32
        filter_num2 = 64
        filter_num3 = 9


        #Conv1のparam -> 3*3のマス目で特徴量を得る
        #C -> filter_num1にchannel数を変更
        self.params['W1'] = np.random.randn(filter_num1, C, filter_size, filter_size) * np.sqrt(2/C)
        self.params['b1'] = np.zeros(filter_num1)

        self.params['W2'] = np.random.randn(filter_num2, filter_num1, filter_size, filter_size) * np.sqrt(2/filter_num1)
        self.params['b2'] = np.zeros(filter_num2)

        self.params['W3'] = np.random.randn(filter_num3, filter_num2, filter_size, filter_size) * np.sqrt(2/filter_num2)
        self.params['b3'] = np.zeros(filter_num3)

        self.layers = OrderedDict()
        self.layers["Conv1"] = Convolution(self.params["W1"], self.params["b1"], stride = 1, pad = 1)
        self.layers["Relu1"] = Relu()
        self.layers["Conv2"] = Convolution(self.params["W2"], self.params["b2"], stride = 1, pad = 1)
        self.layers["Relu2"] = Relu()
        self.layers["Conv3"] = Convolution(self.params["W3"], self.params["b3"], stride = 1, pad = 1)
        self.last_layer = MaskedSoftmaxWithLoss()

    def predict(self, x):
        for layer in self.layers.values():
            x = layer.forward(x)
        return x

    def loss(self, x, t, mask):
        y = self.predict(x)
        return self.last_layer.forward(y, t, mask)
    

    def gradient(self, x, t, mask):
        # forward
        self.loss(x, t, mask)

        # backward
        dout = 1 #微分の初期値: dL/dL = 1
        dout = self.last_layer.backward(dout)

        layers = list(self.layers.values())
        layers.reverse() #listを逆zyんにして逆伝播を計算しやすく

        for layer in layers:
            dout = layer.backward(dout)

        grads = {}
        grads['W1'] = self.layers['Conv1'].dW
        grads['b1'] = self.layers['Conv1'].db
        grads['W2'] = self.layers['Conv2'].dW
        grads['b2'] = self.layers['Conv2'].db
        grads['W3'] = self.layers['Conv3'].dW
        grads['b3'] = self.layers['Conv3'].db

        return grads

