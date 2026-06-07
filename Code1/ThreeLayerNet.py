import sys, os
sys.path.append(os.pardir)
from common.functions import *
from common.gradient import numerical_gradient
from collections import OrderedDict
from common.layers import *

class ThreeLayerNet:

    def __init__(self, input_size, hidden_size, output_size,
                 weight_init_std = 0.01):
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

    def loss(self, x, t, mask):
        batch_size = x.shape[0]
        y = self.predict(x)  # (batch, 729)
        loss = 0
        count = 0
        #mask.shape = [batch, 1] mask[batch,i] = 1の時は計算しない
        for i in range(81):
            active = (mask[:, i] == 0)
            y_cell = y[active, i*9:(i+1)*9]#i*9から(i+1)*9の要素を取ってくる
                                      #batchsize*9の行列0~8, 9~17...
            t_cell = t[active, i*9:(i+1)*9]
            if(y_cell.shape[0] == 0):
                continue

            loss += softmax_loss(y_cell, t_cell)
            count += y_cell.shape[0]#softmax_lossを計算したiマス目のbatchの数
        if(count == 0):
            return 0
        return loss / count


    # def accuracy(self, x, t):
    #     y = self.predict(x)
    #     y = y.reshape(-1, 81, 9)
    #     t = t.reshape(-1, 81, 9)

    #     y_arg = np.argmax(y, axis=2)
    #     t_arg = np.argmax(t, axis=2)

    #     # 盤面完全一致率
    #     correct = np.all(y_arg == t_arg, axis=1)
    #     return np.mean(correct)


    
    def gradient(self, x, t, mask):
        # forward
        y = self.predict(x)
        batch_size = x.shape[0]

        dout = np.zeros_like(y)
        count = 0

        for i in range(81):#loss同様mask[batch, i]==0のみ計算
            active = (mask[:, i] == 0)
            y_cell = y[active, i*9:(i+1)*9]
            t_cell = t[active, i*9:(i+1)*9]
            if(y_cell.shape[0] == 0):
                continue

            dout[active, i*9:(i+1)*9] = (softmax(y_cell) - t_cell)
            count += y_cell.shape[0]
        if(count != 0):
            dout /= count

        # backward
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

