import json
import os
from pathlib import Path
import runpy
Host=runpy.run_path(str(Path(__file__).with_name("platform-smoke.py")))["Host"]

class ReplayingHost(Host):
    def write(self,raw):
        frame=json.loads(raw)
        if frame["type"]!="model_request":
            return super().write(raw)
        self.calls+=1
        key=self.frame["dataset_key"]
        index=self.frame["round_index"]
        if frame.get("tools"):
            allowed=frame["tools"][0]["function"]["parameters"]["properties"]["choice"]["enum"]
            # Force all three planning attempts to fail exactly in the six reported B rounds.
            if (key=="B" and index in (4,5,6,8,9,10)) or (index in (3,7) and self.calls==1):
                message={"content":"invalid truncated plan","tool_calls":[{"id":"bad","function":{"name":"write_training_recipe","arguments":"{\"choice\":"}}]}
            else:
                choice=os.getenv("FORCE_A_FIRST") if key=="A" and index==1 else None
                if choice is not None:
                    assert choice in allowed
                message=self.tool_call("write_training_recipe",{"choice":choice or allowed[0]})
        else:
            message={"content":"accept"}
        finish_reason = None
        if frame.get("tools") and "invalid truncated plan" == message.get("content"):
            finish_reason = "length" if key=="B" and index in (4,5,6) else "tool_calls" if index!=10 else None
        choice_record={"message":message}
        if finish_reason is not None:
            choice_record["finish_reason"]=finish_reason
        self.reply={"type":"model_response","id":frame["id"],"call_id":f"offline-{key}-{index}-{self.calls}",
                    "response":{"choices":[choice_record]}}
