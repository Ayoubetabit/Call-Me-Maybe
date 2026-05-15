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
        for i in range(len(logits_copy)):
            number = False
            if i in self.model.encode(target)[0].tolist():
                logits_copy[i] = logits[i]
            try:
                number = int(self.model.decode([i])[0])
                if '1' in self.model.decode([i])[0]:
                    print(self.model.decode([i])[0])
            except Exception:
                number = 0
            
            if number:
                print("////////")
                logits_copy[i] = logits[i]
        return logits_copy

    def buid_output(self, tokens: list):
        with open("data/output/function_calls.json") as f:
            for e in tokens:
                f.write(self.vocab[e])


    


