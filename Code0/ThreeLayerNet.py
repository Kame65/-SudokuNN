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

    # def loss(self, x, t):
    #     y = self.predict(x)
    #     return self.lastLayer.forward(y, t)
    def loss(self, x, t):
        y = self.predict(x)  # (batch, 729)
        batch_size = x.shape[0]
        loss = 0

        for i in range(81):
            y_cell = y[:, i*9:(i+1)*9]
            t_cell = t[:, i*9:(i+1)*9]
            loss += softmax_loss(y_cell, t_cell)

        return loss / 81 / batch_size

    # def accuracy(self, x, t):
    #     y = self.predict(x)
    #     y = np.argmax(y, axis = 1)
    #     if t.ndim != 1:
    #         t = np.argmax(t, axis = 1)

    #     accuracy = np.sum(y == t) / float(x.shape[0])
    #     return accuracy
    def accuracy(self, x, t):
        y = self.predict(x)
        y = y.reshape(-1, 81, 9)
        t = t.reshape(-1, 81, 9)

        y_arg = np.argmax(y, axis=2)
        t_arg = np.argmax(t, axis=2)

        # 盤面完全一致率
        correct = np.all(y_arg == t_arg, axis=1)
        return np.mean(correct)


    def numerical_gradient(self, x, t):
        loss_W = lambda W: self.loss(x, t)

        grads = {}
        grads['W1'] = numerical_gradient(loss_W, self.params['W1'])
        grads['b1'] = numerical_gradient(loss_W, self.params['b1'])
        grads['W2'] = numerical_gradient(loss_W, self.params['W2'])
        grads['b2'] = numerical_gradient(loss_W, self.params['b2'])
        grads["W3"] = numerical_gradient(loss_W, self.params["W3"])
        grads["b3"] = numerical_gradient(loss_W, self.params["b3"])
        return grads

    # def gradient(self, x, t):
    #     self.loss(x, t)

    #     dout = 1
    #     dout = self.lastLayer.backward(dout)

    #     layers = list(self.layers.values())
    #     layers.reverse()
    #     for layer in layers:
    #         dout = layer.backward(dout)

    #     grads = {}
    #     grads['W1'] = self.layers['Affine1'].dW
    #     grads['b1'] = self.layers['Affine1'].db
    #     grads['W2'] = self.layers['Affine2'].dW
    #     grads['b2'] = self.layers['Affine2'].db
    #     grads['W3'] = self.layers['Affine3'].dW
    #     grads['b3'] = self.layers['Affine3'].db

    #     self.grads = grads

        #     return grads
    def gradient(self, x, t):
        # forward
        y = self.predict(x)
        batch_size = x.shape[0]

        dout = np.zeros_like(y)

        for i in range(81):
            y_cell = y[:, i*9:(i+1)*9]
            t_cell = t[:, i*9:(i+1)*9]

            dout[:, i*9:(i+1)*9] = (softmax(y_cell) - t_cell) / batch_size

        dout /= 81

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

