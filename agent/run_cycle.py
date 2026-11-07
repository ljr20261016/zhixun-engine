# -*- coding: utf-8 -*-
"""
成员一（组长）负责：总调度。
run_cycle 就是整个系统的心脏：一批新数据进来以后，
它按顺序调用成员二和成员三的程序，走完一整圈：
预测 → 查变化 → 找原因 → 判断要不要重练 → 练新的 → 比分数 → 换或留 → 记账。

现在这一版是纯规则版：大模型（Qwen）暂时不在场，靠成员三的判断程序做决定，
闭环照样能跑。后面 PyTRiO 额度到了，再把大模型接进来当"参谋"，
它给建议，最后执行还是走这里的规矩，稳当。
"""

from models.modeling import train_model, predict_model, evaluate_model
from drift.drift_tools import check_drift, diagnose, should_retrain, gate_decision
from records.log_experiment import log_experiment


def make_initial_state(train_data, train_labels, params=None):
    """用第一批带答案的数据，练出第一个模型，建好系统的初始状态。"""
    model = train_model(train_data, train_labels, params)
    score = evaluate_model(model, train_data, train_labels)
    return {
        "model": model,
        "reference_data": train_data,
        "reference_labels": train_labels,
        "current_score": score["accuracy"],
    }


def run_cycle(state, new_data, new_labels=None):
    """
    喂给它：系统当前状态 + 一批新数据（有答案的话把答案也给它）
    它还你：这一批的处理结果（预测、漂移报告、原因、决定、记录编号）
    """
    # 1. 先用现在的模型给这批数据做预测，交出这一批的答案
    predictions = predict_model(state["model"], new_data)

    # 2. 查这批数据和以前比变了没有
    report = check_drift(state["reference_data"], new_data)

    # 3. 如果这批有答案，顺手算一下现在的模型在这批上考多少分
    batch_score = None
    score_change = 0.0
    if new_labels is not None:
        batch_score = evaluate_model(state["model"], new_data, new_labels)["accuracy"]
        score_change = round(batch_score - state["current_score"], 4)

    # 4. 找原因
    reason_text = diagnose(report, score_change)

    # 5. 判断要不要重练
    judge_score = batch_score if batch_score is not None else state["current_score"]
    need, why = should_retrain(report, judge_score)

    decision = "keep"
    decision_reason = why
    new_score = None

    # 6. 要练就练一个新的，比一比，过关才换
    if need and new_labels is not None:
        candidate = train_model(new_data, new_labels, {})
        new_score = evaluate_model(candidate, new_data, new_labels)["accuracy"]
        decision, decision_reason = gate_decision(batch_score, new_score)
        if decision == "deploy":
            state["model"] = candidate
            state["reference_data"] = new_data
            state["reference_labels"] = new_labels
            state["current_score"] = new_score

    # 7. 记账
    record_id = log_experiment({
        "batch_rows": len(new_data),
        "drift_score": report["drift_score"],
        "changed_columns": report["changed_columns"],
        "diagnosis": reason_text,
        "batch_score": batch_score,
        "retrain": need,
        "new_score": new_score,
        "decision": decision,
        "decision_reason": decision_reason,
    })

    return {
        "predictions": predictions,
        "drift_report": report,
        "diagnosis": reason_text,
        "batch_score": batch_score,
        "retrain": need,
        "decision": decision,
        "decision_reason": decision_reason,
        "record_id": record_id,
    }
