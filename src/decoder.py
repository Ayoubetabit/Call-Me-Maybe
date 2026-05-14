from llm_sdk import Small_LLM_Model
# from pydantic import BaseModel
import json

class Decoder():
    model: Small_LLM_Model = Small_LLM_Model()
    with open(model.get_path_to_vocab_file()) as f:
        vocab = json.load(f)

    def mask_logits(self, logits: list[float], target: list):
        logits_copy: list[float] = [float("-inf")] * len(logits)
        for i in range(len(logits_copy)):
            if i in target:
                logits_copy[i] = logits[i]
        return logits_copy

    def buid_output(self, tokens: list):
        with open("data/output/function_calls.json") as f:
            for e in tokens:
                f.write(vocab[e])


    


