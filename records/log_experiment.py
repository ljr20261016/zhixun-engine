# -*- coding: utf-8 -*-
"""
成员三负责：实验记录。
现在先把记录写到本地文件 records/experiments_log.jsonl，
保证每次实验都有账可查。等 SwanLab 按官方规范接好以后，
把这个函数里面的写入方式换成 SwanLab 的，其他人的代码不用改。
"""

import json
import os

_LOG_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "experiments_log.jsonl")


def log_experiment(info):
    """
    喂给它：这次实验的全部信息（一个字典）
    它还你：这条记录的编号，比如 exp-001
    """
    count = 0
    if os.path.exists(_LOG_FILE):
        with open(_LOG_FILE, "r", encoding="utf-8") as f:
            count = sum(1 for _ in f)
    record_id = "exp-%03d" % (count + 1)
    record = {"record_id": record_id, "info": info}
    with open(_LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record_id
