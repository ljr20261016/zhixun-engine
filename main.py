# -*- coding: utf-8 -*-
"""
演示程序：自己造三批假数据，证明整个闭环能自己跑完一圈。
- 第一批：正常数据，用来练第一个模型
- 第二批：和第一批差不多的数据，系统应该判断"不用重练"
- 第三批：故意改坏的数据（数据漂移），系统应该发现、重练、换上新模型

运行方法：在 zhixun-engine 文件夹里执行  python main.py
11月9日官方数据到了以后，把造假数据的部分换成读官方数据就行，
主循环 run_cycle 不用动。
"""

import random

from agent.run_cycle import make_initial_state, run_cycle


def make_batch(n, center0, center1, seed):
    """造一批假数据：两类数据，分别围着两个中心点随机散布。"""
    rnd = random.Random(seed)
    data, labels = [], []
    for _ in range(n):
        label = rnd.choice([0, 1])
        center = center0 if label == 0 else center1
        row = [rnd.gauss(c, 0.6) for c in center]
        data.append(row)
        labels.append(label)
    return data, labels


def show(title, result):
    print("=" * 50)
    print(title)
    print("漂移分数：", result["drift_report"]["drift_score"],
          " 变化的列：", [c + 1 for c in result["drift_report"]["changed_columns"]])
    print("原因判断：", result["diagnosis"])
    print("本批分数：", result["batch_score"])
    print("要不要重练：", result["retrain"])
    print("最后决定：", result["decision"], "——", result["decision_reason"])
    print("实验记录编号：", result["record_id"])


def main():
    # 第一批：正常数据，类别0围着(0,0,0)，类别1围着(2,2,0)
    train_data, train_labels = make_batch(200, (0, 0, 0), (2, 2, 0), seed=1)
    state = make_initial_state(train_data, train_labels)
    print("第一个模型练好了，在训练数据上的分数：", state["current_score"])

    # 第二批：差不多的数据，应该不用重练
    batch1, labels1 = make_batch(100, (0, 0, 0), (2, 2, 0), seed=2)
    show("第二批（正常数据）", run_cycle(state, batch1, labels1))

    # 第三批：类别1的中心挪近了（传感器漂移，数据变坏），应该重练并换新模型
    batch2, labels2 = make_batch(100, (0, 0, 0), (0.8, 0.8, 0), seed=3)
    show("第三批（漂移数据）", run_cycle(state, batch2, labels2))


if __name__ == "__main__":
    main()
