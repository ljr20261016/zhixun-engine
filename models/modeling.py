# -*- coding: utf-8 -*-
"""
成员二负责：模型的训练、预测、打分三件套。
现在里面是一个能真正跑起来的最简模型（最近质心分类器），
先保证全队流程能通。11月9日官方数据到了以后，
成员二把 train_model 里面的训练方法换成随机森林等正式算法，
函数的输入输出格式不要变，其他人的代码就不用改。
"""

import math


def _distance(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def train_model(data, labels, params=None):
    """
    喂给它：数据（每行一条，每列一个特征）+ 每条数据的答案 + 参数
    它还你：一个练好的模型（一本"字典"，记录每个类别的中心点）
    """
    params = params or {}
    sums = {}
    counts = {}
    for row, label in zip(data, labels):
        if label not in sums:
            sums[label] = [0.0] * len(row)
            counts[label] = 0
        for i, value in enumerate(row):
            sums[label][i] += value
        counts[label] += 1
    centroids = {}
    for label, total in sums.items():
        centroids[label] = [v / counts[label] for v in total]
    model = {
        "kind": "nearest_centroid",
        "centroids": centroids,
        "params": params,
        "trained_rows": len(data),
    }
    return model


def predict_model(model, data):
    """
    喂给它：练好的模型 + 一批没有答案的数据
    它还你：每条数据的预测答案
    """
    centroids = model["centroids"]
    predictions = []
    for row in data:
        best_label = None
        best_dist = None
        for label, center in centroids.items():
            d = _distance(row, center)
            if best_dist is None or d < best_dist:
                best_dist = d
                best_label = label
        predictions.append(best_label)
    return predictions


def evaluate_model(model, data, labels):
    """
    喂给它：练好的模型 + 一批带答案的数据
    它还你：分数，固定格式 {"accuracy": 准确率, "samples": 条数}
    """
    predictions = predict_model(model, data)
    correct = sum(1 for p, t in zip(predictions, labels) if p == t)
    accuracy = correct / len(labels) if labels else 0.0
    return {"accuracy": round(accuracy, 4), "samples": len(labels)}
