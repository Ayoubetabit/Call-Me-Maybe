import math
from .tools import ToolsRepo
from llm_sdk import Small_LLM_Model
from pydantic import BaseModel, PrivateAttr, Field
from typing import Any


class LogitsManager(BaseModel):

    class Config:
        arbitrary_types_allowed = True

    model: Small_LLM_Model
    user_request: str = Field(default="")
    _tools_repo: ToolsRepo = PrivateAttr(default=ToolsRepo())

    def _build_number_ids(self) -> list[int]:
        result: list[int] = []
        valid_chars: str = '0123456789.-'
        for e in valid_chars:
            result += self.model.encode(e)[0].tolist()
        return result

    def _encode(self, string: str | list[str]) -> list[int]:
        res: list[int] = []
        if isinstance(string, list):
            for e in string:
                for t in self.model.encode(e)[0].tolist():
                    res.append(t)
            return res
        else:
            res = self.model.encode(string)[0].tolist()
            return res

    def _get_logits(self, tokens: list[int]) -> list[float]:
        return self.model.get_logits_from_input_ids(tokens)

    def mask_number_logits(self, tokens: list[int]) -> list[int]:
        tokens_copy: list[int] = tokens.copy()
        best_ids: list[int] = []
        targets: list[int] = self._build_number_ids() + [220]

        for i in range(10):
            logits: list[float] = self._get_logits(tokens_copy)
            masked_logits: list[float] = [float(-math.inf)] * len(logits)
            for t in targets:
                if t < len(logits):
                    masked_logits[t] = logits[t]
            best_id: int = masked_logits.index(max(masked_logits))
            logits_max: int = logits.index(max(logits))
            if logits_max not in targets:
                break
            if i == 0:
                try:
                    full_number: str = self._tools_repo.number_auto_complete(
                        self.model.decode([best_id]),
                        self.user_request)
                except Exception:
                    continue
                best_ids += self._encode(full_number)
                tokens_copy += self._encode(full_number)
                start: int = self.user_request.index(full_number) +\
                    len(full_number)
                self.user_request = self.user_request[start:]
                continue
            best_ids.append(best_id)
            tokens_copy.append(best_id)
        if not best_ids:
            return self._encode("\"Unknown parameters\"")

        return best_ids

    def _stop_loop(self, token_str: str,
                   best_ids: list[int], tokens_copy: list[int]) -> bool:
        stop_chars: list[str] = ["\n", "\t", "\"", "\r", "}"]
        c: str | None = next(
            (char for char in stop_chars if char in token_str), None
        )
        if c or not token_str:
            if c and len(token_str) > 1:
                prefix: str = token_str.split(c)[0]
                if prefix:
                    if not any(s in prefix for s in stop_chars + ["\\"]):
                        best_ids += self._encode(prefix)
                        tokens_copy += self._encode(prefix)
            return True
        return False

    def mask_source_string_logits(self, tokens: list[int]) -> list[int]:
        tokens_copy: list[int] = tokens.copy()
        best_ids: list[int] = []
        stop_trigger: bool = False
        logits: list[float] = self._get_logits(tokens_copy)
        masked_logits: list[float] = logits.copy()
        best_id: int = masked_logits.index(max(masked_logits))
        token_str: str = self.model.decode([best_id])
        for _ in range(40):

            if self._stop_loop(token_str, best_ids, tokens_copy):
                break
            source_str: str = self._tools_repo.string_auto_complete(
                token_str,
                self.user_request,
                stop_trigger
            )
            if not source_str:
                stop_trigger = True
                continue
            source_str_tokens: list[int] = self._encode(source_str)
            best_ids += source_str_tokens
            tokens_copy += source_str_tokens
            logits = self._get_logits(tokens_copy)
            masked_logits = logits.copy()
            best_id = masked_logits.index(max(masked_logits))
            token_str = self.model.decode([best_id])
            if self._stop_loop(token_str, best_ids, tokens_copy):
                break
            stop_trigger = True

            best_ids.append(best_id)
            tokens_copy.append(best_id)

        entire_string: str = self.model.decode(best_ids)

        entire_string = entire_string.replace('\\', '\\\\')
        entire_string = entire_string.replace('"', '\\"')
        entire_string = entire_string.replace('\n', '\\n')
        best_ids = self._encode(entire_string)
        return best_ids
        return best_ids

    def mask_string_logits(self, tokens: list[int]) -> list[int]:
        tokens_copy: list[int] = tokens.copy()
        best_ids: list[int] = []
        for _ in range(40):
            logits: list[float] = self._get_logits(tokens_copy)
            masked_logits: list[float] = logits.copy()
            best_id: int = masked_logits.index(max(masked_logits))
            token_str: str = self.model.decode([best_id])

            if self._stop_loop(token_str, best_ids, tokens_copy):
                break

            best_ids.append(best_id)
            tokens_copy.append(best_id)

        entire_string: str = self.model.decode(best_ids)
        entire_string = entire_string.replace('\\', '\\\\')
        entire_string = entire_string.replace('"', '\\"')
        entire_string = entire_string.replace('\n', '\\n')
        best_ids = self._encode(entire_string)
        return best_ids

    def mask_name_logits(self, tokens: list[int],
                         targets: dict[str, Any]) -> list[int]:
        target_ids: list[str] = [
            str(i) for i in range(len(targets["names_list"]))
        ]
        encoded_names: list[int] = self._encode(targets["names_list"])
        encoded_targets: list[int] = self._encode(target_ids)
        best_ids: list[int] = []
        max_len: int = len(max(target_ids, key=lambda x: len(x)))
        for _ in range(max_len):
            logits: list[float] = self._get_logits(tokens)
            logits_mask: list[float] = [-math.inf] * len(logits)
            for e in encoded_targets:
                logits_mask[e] = logits[e]
            true_id: int = logits.index(max(logits))
            if true_id not in encoded_names:
                if true_id not in encoded_targets:
                    break
            best_id: int = logits_mask.index(max(logits_mask))
            best_ids.append(best_id)
        best_ids_str: str = self.model.decode(best_ids)
        if best_ids_str:
            index: int = int(self.model.decode(best_ids))
        else:
            return self._encode("Unknown function")
        return self._encode(targets["names_list"][index])
