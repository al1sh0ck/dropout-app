"""Функции препроцессинга из ноутбука Week 2/3.

Важно: joblib сохраняет ссылки на эти функции по имени модуля.
Поэтому в ноутбуке команды их нужно импортировать отсюда, а не определять заново.
"""
import numpy as np


def column_ratio(X):
    X = np.asarray(X, dtype=float)
    return np.divide(X[:, [0]], X[:, [1]], out=np.full((len(X), 1), np.nan), where=X[:, [1]] != 0)


def ratio_name(function_transformer, feature_names_in):
    return ["ratio"]


def column_diff(X):
    X = np.asarray(X, dtype=float)
    return X[:, [1]] - X[:, [0]]


def diff_name(function_transformer, feature_names_in):
    return ["diff"]


def any_positive(X):
    X = np.asarray(X, dtype=float)
    return (X.sum(axis=1, keepdims=True) > 0).astype(float)


def any_name(function_transformer, feature_names_in):
    return ["any"]


def zero_to_nan(X):
    X = np.asarray(X, dtype=float).copy()
    X[X == 0] = np.nan
    return X