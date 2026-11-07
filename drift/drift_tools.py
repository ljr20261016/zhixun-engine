# -*- coding: utf-8 -*-
"""
成员三负责：查变化、找原因、判断要不要重练、决定上线还是回滚。
现在 check_drift 用的是最简单的办法（比每一列的平均值挪了多少），
先保证流程能通。后面成员三再把 PSI、KS 等正式方法换进来，
函数的输入输出格式不要变。
"""

# 漂移分数超过这个数，就认为"变了很多"
DRIFT_THRESHOLD = 0.5
# 模型准确率低于这个数，就算数据没大变也建议重练
SCORE_THRESHOLD = 0.7


def _column_means(data):
    cols = len(data[0])
    means = []
    for c in range(cols):
        means.append(sum(row[c] for row in data) / len(data))
    return means


def _column_stds(data, means):
    cols = len(data[0])
    stds = []
    for c in range(cols):
        var = sum((row[c] - means[c]) ** 2 for row in data) / len(data)
        stds.append(var ** 0.5)
    return stds


def check_drift(old_data, new_data):
    """
    喂给它：老数据 + 新数据
    它还你：漂移报告（总漂移分数、哪几列变了、每列的分数）
    """
    old_means = _column_means(old_data)
    old_stds = _column_stds(old_data, old_means)
    new_means = _column_means(new_data)
    column_scores = []
    for c in range(len(old_means)):
        shift = abs(new_means[c] - old_means[c])
        score = shift / (old_stds[c] + 1e-9)
        column_scores.append(round(score, 4))
    changed = [c for c, s in enumerate(column_scores) if s >= DRIFT_THRESHOLD]
    return {
        "drift_score": max(column_scores) if column_scores else 0.0,
        "changed_columns": changed,
        "column_scores": column_scores,
    }


def diagnose(report, score_change):
    """
    喂给它：漂移报告 + 模型分数的变化
    它还你：一句话说明最可能的原因
    """
    if report["changed_columns"]:
        cols = "、".join("第%d列" % (c + 1) for c in report["changed_columns"])
        return "%s数据变化明显，可能是传感器老化或工况变化；模型分数变化 %+.4f" % (cols, score_change)
    return "未发现明显数据变化；模型分数变化 %+.4f" % score_change


def should_retrain(report, current_score):
    """
    喂给它：漂移报告 + 当前模型分数（0到1）
    它还你：(要不要重练, 一句理由)
    """
    if report["drift_score"] >= DRIFT_THRESHOLD:
        return True, "漂移分数 %.4f 超过门限 %.2f，数据变了很多" % (report["drift_score"], DRIFT_THRESHOLD)
    if current_score < SCORE_THRESHOLD:
        return True, "模型分数 %.4f 低于门限 %.2f，考得太差" % (current_score, SCORE_THRESHOLD)
    return False, "数据没大变，分数也还行，不折腾，省资源"


def gate_decision(old_score, new_score):
    """
    喂给它：旧模型分数 + 新模型分数（可以是数字，也可以是 {"accuracy": ...}）
    它还你：(决定, 一句理由)，决定只有两种：deploy=换上新模型，rollback=留旧的
    """
    old_v = old_score["accuracy"] if isinstance(old_score, dict) else old_score
    new_v = new_score["accuracy"] if isinstance(new_score, dict) else new_score
    if new_v >= old_v:
        return "deploy", "新模型 %.4f 不比旧模型 %.4f 差，换上新的" % (new_v, old_v)
    return "rollback", "新模型 %.4f 比旧模型 %.4f 差，留旧的，新模型扔掉" % (new_v, old_v)
