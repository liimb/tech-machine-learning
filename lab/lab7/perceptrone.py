import numpy as np

class Affine:
    def __init__(self, in_features, out_features):

        self.W = np.random.randn(in_features, out_features) * np.sqrt(2.0 / in_features)
        self.b = np.zeros((1, out_features))

    def forward(self, x):
        self.x = x
        return x @ self.W + self.b

    def backward(self, dout):
        self.dW = self.x.T @ dout
        self.db = np.sum(dout, axis=0, keepdims=True)
        dx = dout @ self.W.T
        return dx


class ReLU:
    def forward(self, x):
        self.x = x
        return np.maximum(0, x)

    def backward(self, dout):
        dx = dout * (self.x > 0)
        return dx


class Sigmoid:
    def forward(self, x):
        self.out = 1.0 / (1.0 + np.exp(-x))
        return self.out

    def backward(self, dout):
        return dout * self.out * (1.0 - self.out)


class Tanh:
    def forward(self, x):
        self.out = np.tanh(x)
        return self.out

    def backward(self, dout):
        return dout * (1.0 - self.out ** 2)
    
class Softmax:
    def forward(self, x):
        shifted = x - np.max(x, axis=1, keepdims=True)
        exp_x = np.exp(shifted)
        self.out = exp_x / np.sum(exp_x, axis=1, keepdims=True)
        return self.out
    
    def backward(self, dout):
        return dout


class FeedForwardNetwork:
    def __init__(self, layers):
        self.layers = layers

    def forward(self, x):
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def backward(self, grad):
        for layer in reversed(self.layers):
            grad = layer.backward(grad)
        return grad

    def trainable_layers(self):
        return [l for l in self.layers if hasattr(l, 'W')]


class MSELoss:
    def forward(self, y_pred, y_true):
        self.y_pred = y_pred
        self.y_true = y_true
        self.m = y_true.shape[0]
        return np.mean((y_pred - y_true) ** 2)

    def backward(self):
        return 2.0 * (self.y_pred - self.y_true) / self.m


class CrossEntropyLoss:
    def forward(self, logits, y_true):
        self.y_true = y_true
        self.m = y_true.shape[0]
        exps = np.exp(logits - np.max(logits, axis=1, keepdims=True))
        self.probs = exps / np.sum(exps, axis=1, keepdims=True)
        eps = 1e-8
        loss = -np.sum(y_true * np.log(self.probs + eps)) / self.m
        return loss

    def backward(self):
        return (self.probs - self.y_true) / self.m

class SGD:
    def __init__(self, layers, lr=0.01):
        self.trainable = [l for l in layers if hasattr(l, 'W')]
        self.lr = lr

    def step(self):
        for l in self.trainable:
            l.W -= self.lr * l.dW
            l.b -= self.lr * l.db

def train_perceptrone(model, optimizer, loss_fn, X, y, epochs=1000, verbose=False):
    for epoch in range(epochs):

        out = model.forward(X)
        loss = loss_fn.forward(out, y)

        dout = loss_fn.backward()
        model.backward(dout)

        optimizer.step()

        if verbose:
            print(f"Epoch {epoch}, loss = {loss:.6f}")
    return loss
