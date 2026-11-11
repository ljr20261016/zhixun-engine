# -*- coding: utf-8 -*-
"""
成员三负责：实验记录。
默认持久化到本地 records/experiments_log.jsonl。
在 ExperimentRecorder 上下文中，自动使用该运行的日志和可选 SwanLab 后端。
输入 info 字典及返回记录编号的约定保持不变。
"""

import os
from .experiment_recorder import active_recorder, append_record

_LOG_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "experiments_log.jsonl")


def log_experiment(info):
    """
    喂给它：这次实验的全部信息（一个字典）
    它还你：这条记录的编号，比如 exp-001
    """
    recorder = active_recorder()
    if recorder is not None:
        return recorder.log(info)
    return append_record(_LOG_FILE, info)["record_id"]
