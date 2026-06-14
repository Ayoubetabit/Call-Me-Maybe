import json
import math
from .tools import ToolsRepo
from llm_sdk import Small_LLM_Model

class LogitsManager():
    def __init__(self, model):
        self.model: Small_LLM_Model = model
        self.user_request: str
        self.tools_repo = ToolsRepo
        with open(model.get_path_to_vocab_file()) as f:
            self.vocab = json.load(f)

    def _build_number_ids(self) -> list[int]:
        result = []
        valid_chars = '0123456789.-},"'
        for e in valid_chars:
            result += self.model.encode(e)[0].tolist()
        return result

    def _encode(self,data):
        if isinstance(data, list):
            res = set()
            for e in data:
                for t in self.model.encode(e)[0].tolist():
                    res.add(t)
            return res
        else:
            res = []
            res = self.model.encode(data)[0].tolist()
            return res

    def _get_logits(self, tokens: list[int]):
        return self.model.get_logits_from_input_ids(tokens)

    def mask_number_logits(self, tokens):
        tokens_copy = tokens.copy()
        best_ids = []
        targets = self._build_number_ids() + [220]

        for i in range(10):
            logits = self._get_logits(tokens_copy)
            masked_logits = [float(-math.inf)] * len(logits)
            for t in targets:
                if t < len(logits):
                    masked_logits[t] = logits[t]
            best_id = masked_logits.index(max(masked_logits))
            if best_id in [1, 11 , 92]:
                break
            logits_max = logits.index(max(logits))
            if not logits_max in targets:
                break
            if i == 0:
                try:
                    full_number = self.tools_repo.number_auto_complete(
                        self.model.decode(best_id),
                        self.user_request)
                except Exception:
                    continue
                best_ids += self._encode(full_number)
                tokens_copy += self._encode(full_number)
                self.user_request =\
                    self.user_request[
                    self.user_request.index(full_number)\
                    + len(full_number):]
                print(full_number, end=" | ")
                continue
            print(self.model.decode(best_id), end=" | ")
            best_ids.append(best_id)
            tokens_copy.append(best_id)
        return best_ids

    def mask_string_logits(self, tokens):
        tokens_copy = tokens.copy()
        best_ids = []
        for _ in range(40):
            logits = self._get_logits(tokens_copy)
            masked_logits = logits.copy()
            best_id = masked_logits.index(max(masked_logits))
            token_str = self.model.decode(best_id)
            stop_chars = ["\n", "\t","\"","\r", "}"]
            
            c = next((char for char in stop_chars if char in token_str), None)
            if c or not token_str:
                if c and len(token_str) > 1:
                    prefix = token_str.split(c)[0]
                    if prefix:
                        if not any(s in prefix for s in stop_chars + ["\\"]):
                            print(prefix)
                            best_ids += self._encode(prefix)
                            tokens_copy += self._encode(prefix)
                break
            best_ids.append(best_id)
            tokens_copy.append(best_id)
            
        return best_ids

   
    def mask_name_logits(self, tokens, targets: dict) -> list[int]:
        target_ids = [str(i) for i in range(len(targets["names_list"]))]
        encoded_names = self._encode(targets["names_list"])
        encoded_targets = self._encode(target_ids)
        best_ids = []
        max_len = len(max(target_ids, key=lambda x: len(x)))
        for _ in range(max_len):
            logits = self._get_logits(tokens)
            logits_mask = [-math.inf] * len(logits)
            for e in encoded_targets:
                logits_mask[e] = logits[e]
            true_id = logits.index(max(logits))
            if not true_id in encoded_names:
                if not true_id in encoded_targets:
                    break
            best_id = logits_mask.index(max(logits_mask))
            best_ids.append(best_id)
        index = int(self.model.decode(best_ids))
        return self._encode(targets["names_list"][index])
