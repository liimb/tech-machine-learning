import numpy as np


def get_MAE(y_test: np.ndarray, y_pred: np.ndarray):
    return np.mean(np.abs(y_test - y_pred))


def get_MSE(y_test: np.ndarray, y_pred: np.ndarray):
    return np.mean((y_test - y_pred) ** 2)


def get_RMSE(y_test: np.ndarray, y_pred: np.ndarray):
    return np.sqrt(get_MSE(y_test=y_test, y_pred=y_pred))


def get_MAPE(y_test: np.ndarray, y_pred: np.ndarray):
    return np.mean(np.abs((y_test - y_pred) / y_test))


def get_R2(y_test: np.ndarray, y_pred: np.ndarray):
    y_avg = np.mean(y_test)
    return 1 - get_MSE(y_test=y_test, y_pred=y_pred) / np.mean((y_test - y_avg) ** 2)


def print_all_metrics(y_test: np.ndarray, y_pred: np.ndarray):
    print(f"MAE: {get_MAE(y_test, y_pred)}")
    print(f"MSE: {get_MSE(y_test, y_pred)}")
    print(f"RMSE: {get_RMSE(y_test, y_pred)}")
    print(f"MAPE: {get_MAPE(y_test, y_pred)}")
    print(f"R^2: {get_R2(y_test, y_pred)}")
