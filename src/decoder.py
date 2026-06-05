from llm_sdk import Small_LLM_Model
# from pydantic import BaseModel
import json
import math


class Decoder():
    model: Small_LLM_Model = Small_LLM_Model()
    with open(model.get_path_to_vocab_file()) as f:
        vocab = json.load(f)

    def mask_logits(self, logits: list[float], target: list):
        logits_copy: list[float] = [float(-math.inf)] * len(logits)
        for e in target:
            if < len(logits):
                    logits_copy[e] = logits[e]
        return logits_copy

    def buid_output(self, tokens: list):
        with open("data/output/function_calls.json") as f:
            for e in tokens:
                f.write(self.vocab[e])


    


