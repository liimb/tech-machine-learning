import math
import numpy as np


def get_MAE(y_test: np.ndarray, y_pred: np.ndarray):
    sum = 0
    m = len(y_test)

    for i in range(m):
        sum += abs(y_test[i] - y_pred[i])

    return sum / m


def get_MSE(y_test, y_pred):
    sum = 0
    m = len(y_test)

    for i in range(m):
        sum += (y_test[i] - y_pred[i]) ** 2

    return sum / m


def get_RMSE(y_test, y_pred):
    sum = 0
    m = len(y_test)

    for i in range(m):
        sum += (y_test[i] - y_pred[i]) ** 2

    return math.sqrt(1 / m)


def get_MAPE(y_test, y_pred):
    sum = 0
    m = len(y_test)

    for i in range(m):
        sum += abs((y_test[i] - y_pred[i]) / y_test[i])

    return sum / m


def get_R2(y_test, y_pred):
    sum = 0
    m = len(y_test)

    y_avg = 0

    for i in range(m):
        y_avg += y_test[i]

    y_avg = y_avg / m

    mse = get_MSE(y_test=y_test, y_pred=y_pred)

    for i in range(m):
        sum += abs((y_test[i] - y_avg) ** 2)

    return 1 - mse / (sum / m)
