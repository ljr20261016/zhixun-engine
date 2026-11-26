"""Local bridge between member-2 model API and member-3 gate/records."""
import numpy as np
from drift.policies import assess_candidate
from records.log_experiment import log_experiment

TASK_PROFILE = {"gas": "A", "bearing": "B", "cmapss": "C"}

class Member2Bridge:
    def __init__(self, model_api):
        self.api = model_api

    def predict_values(self, model, data):
        rows = self.api.predict_model(model, data)
        if model.meta["task"] == "regression":
            values = np.array([row["outputs"]["value"] for row in rows], dtype=float)
        else:
            classes = model.meta["classes"]
            values = []
            for row in rows:
                scores = row["outputs"]
                if [s["label"] for s in scores] != classes:
                    raise ValueError("Prediction class order differs from checkpoint")
                probabilities = np.asarray([s["score"] for s in scores], dtype=float)
                if probabilities.size == 0 or not np.isfinite(probabilities).all():
                    raise ValueError("Empty or nonfinite classification scores")
                values.append(int(np.argmax(probabilities)))
            values = np.array(values, dtype=int)
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite prediction")
        return values

    def run_trial(self, task, train_path, config, parent_checkpoint, *, train_ids,
                  validation_ids, train_groups=None, validation_groups=None, historical_data=None):
        profile = TASK_PROFILE[task]
        history_id = log_experiment({"phase": "experiment_started", "task": task,
                                    "parent_checkpoint": str(parent_checkpoint),
                                    "parameters": {k:v for k,v in config.items() if k in ("epochs","learning_rate","batch_size")}})
        try:
            result = self.api.train_model(task, train_path, config, parent_checkpoint)
        except Exception as error:
            log_experiment({"phase": "experiment_failed", "start_record_id": history_id,
                            "failure_stage": "training", "error_type": type(error).__name__})
            raise
        if result["status"] != "success":
            log_experiment({"phase":"experiment_failed", "start_record_id":history_id,"training":result})
            return {"training":result,"gate":None,"selected_checkpoint":str(parent_checkpoint)}
        # train_model evaluates the same supplied evaluation file before and after.
        try:
            historical = {}
            if historical_data is not None:
                historical = {
                    "historical_old": self.api.evaluate_model(self.api.load_model(parent_checkpoint), historical_data),
                    "historical_new": self.api.evaluate_model(self.api.load_model(result["checkpoint"]), historical_data),
                }
            gate = assess_candidate(result["metrics_before"], result["metrics"], profile=profile,
                old_evaluation_id=result["validation_sha256"], new_evaluation_id=result["validation_sha256"],
                train_ids=train_ids, validation_ids=validation_ids,
                train_group_ids=train_groups, validation_group_ids=validation_groups, **historical)
        except Exception as error:
            log_experiment({"phase": "experiment_failed", "start_record_id": history_id,
                            "failure_stage": "candidate_evaluation", "error_type": type(error).__name__})
            raise
        selected = result["checkpoint"] if gate["decision"] == "deploy" else str(parent_checkpoint)
        record_id = log_experiment({"phase":"trial_decision", "start_record_id":history_id,
                                   "training":result,"gate":gate,"selected_checkpoint":selected})
        return {"training":result,"gate":gate,"selected_checkpoint":selected,"record_id":record_id}
