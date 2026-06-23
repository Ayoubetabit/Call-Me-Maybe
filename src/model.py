from llm_sdk import Small_LLM_Model
from pydantic import BaseModel, model_validator, PrivateAttr
from .logits_manager import LogitsManager
from .parser import PromptInput
from typing import Any


class Model(BaseModel):

    class Config:
        arbitrary_types_allowed = True

    model: Small_LLM_Model
    fn_def: list[dict[str, Any]]
    prompts: list[PromptInput]
    output_path: str

    _picked_fn_name: str = PrivateAttr(default="")
    _logits_manager: LogitsManager = PrivateAttr()
    _user_request: str = PrivateAttr(default="")
    _start: bool = PrivateAttr(default=True)
    _first_eight: bool = PrivateAttr(default=True)
    _end: bool = PrivateAttr(default=False)

    @model_validator(mode="after")
    def set_data(self) -> 'Model':
        self._logits_manager = LogitsManager(model=self.model)
        return self

    @staticmethod
    def create_targets(
                    data: list[dict[str, Any]], prompt: str
                       ) -> dict[str, Any]:
        param_keys: list[str] = []
        names: list[str] = []
        param_values: list[str] = []

        for element in data:
            param_keys += list(element["parameters"].keys())
            for k, v in element.items():
                if k == "name":
                    names.append(v)
                if k == "parameters":
                    for _, pv in v.items():
                        param_values += pv.values()

        names_data: dict[str, list[str]] = {
            "names_list": names,
        }
        return {
            "prompt": prompt,
            "name": names_data,
            "parameters": (param_keys, param_values)
        }

    def _encode(self, string: str) -> list[int]:
        res: list[int] = []
        res = self.model.encode(string)[0].tolist()
        return res

    def prompt_builder(self) -> str:
        function_data: list[dict[str, Any]] = self.fn_def
        fn_lines: list[str] = []
        for i, fn in enumerate(function_data):

            params: str = ", ".join(
                    [
                        f"{name}: {param_type}"
                        for name, info in fn["parameters"].items()
                        for param_type in [
                            "float"
                            if info["type"] == "number"
                            else info["type"]
                        ]
                    ]
                )
            fn_lines.append(
                f"  {i}: {fn['description']} "
                f"[{fn['name']}({params})]"
            )
        fn_desc: str = "\n".join(fn_lines)
        return (
            "Task: find the function ID that matches the request.\n"
            "Rules:\n"
            "1. Respect float type.\n"
            "2. Regular expressions must be perfectly complete.\n"
            "3. Close all brackets/parentheses.\n"
            "4. When a parameter represents a replacement "
            "character or symbol, output the literal symbol itself"
            ", not its verbal description.\n\n"
            f"Available functions:\n{fn_desc}\n\n"
        )

    def get_word(self, tokens: list[int], word_type: str,
                 word: dict[str, Any] | str, is_name: bool) -> list[int]:
        tmp_tokens: list[int] = []
        tmp_tokens += self._encode("\"")
        if is_name and isinstance(word, dict):
            name_tokens: list[int] = self._logits_manager.mask_name_logits(
                tokens + tmp_tokens,
                word
                )
            tmp_tokens += name_tokens
            self._picked_fn_name = self.model.decode(name_tokens)
        elif isinstance(word, str):
            word = word.replace('\\', '\\\\')
            word = word.replace('"', '\\"')
            word = word.replace('\n', '\\n')
            tmp_tokens += self._encode(word)
        tmp_tokens += self._encode("\"")
        if word_type == "key":
            tmp_tokens += self._encode(':')
        elif word_type == "value":
            tmp_tokens += self._encode(',')
        return tmp_tokens

    def get_brackets(self, position: str) -> list[int]:
        tmp_tokens: list[int] = []
        if position == "start":
            tmp_tokens = self._encode('[{')
        elif position == "end":
            tmp_tokens = self._encode('}]')
        elif position == "sep":
            tmp_tokens = self._encode('},{')

        return tmp_tokens

    def get_params(self, tokens: list[int],
                   data: list[dict[str, Any]]) -> list[int]:
        generated: list[int] = []
        picked_fn: dict[str, Any] = {}
        for fn in data:
            if fn["name"] == self._picked_fn_name:
                picked_fn = fn
        if not picked_fn:
            generated += self._encode('{')
            generated += self.get_word(tokens + generated,
                                       "key", "error", False)
            generated += self._encode("\"Unknown parameters\"}")
            return generated
        params: dict[str, Any] = picked_fn["parameters"]
        generated += self._encode('{')
        c: int = 0
        self._logits_manager.user_request = self._user_request
        for k, v in params.items():
            generated += self.get_word(tokens + generated, "key", k, False)
            if v["type"] in ["number", "integer"]:
                generated += self._logits_manager.mask_number_logits(
                    tokens + generated)
            else:
                generated += self._encode('"')
                if k == "source_string":
                    generated += self._logits_manager.\
                        mask_source_string_logits(tokens + generated)
                else:
                    generated += self._logits_manager.\
                        mask_string_logits(tokens + generated)
                generated += self._encode('"')
            c += 1
            if c < len(params.items()):
                generated += self._encode(',')
        generated += self._encode('}')
        return generated

    def controller(self, targets: dict[str, Any],
                   tokens: list[int]) -> list[int]:
        generated: list[int] = []
        tokens_copy: list[int]
        if self._start:
            generated += self.get_brackets("start")
        if not self._first_eight:
            tokens_copy = tokens
            tokens_copy += self.get_brackets("start")
        else:
            tokens_copy = tokens

        for i in range(3):
            generated += self.get_word(tokens_copy + generated,
                                       "key", list(targets.keys())[i], False)
            if i == 0:
                generated += self.get_word(tokens_copy + generated,
                                           "value", list(targets.values())[i],
                                           False)
            elif i == 1:
                generated += self.get_word(tokens_copy + generated, "value",
                                           list(targets.values())[i], True)
            else:
                generated += self.get_params(tokens_copy + generated,
                                             self.fn_def)
        if self._end:
            generated += self.get_brackets("end")
        else:
            generated += self.get_brackets("sep")

        return generated

    def proess(self) -> str:
        generated: list[int] = []
        res: str
        for i, p in enumerate(self.prompts):
            if i == len(self.prompts) - 1:
                self._end = True
            builded_prompt: str = self.prompt_builder()
            self._user_request = p.prompt
            tokens: list[int] = self._encode(builded_prompt)
            targets: dict[str, Any] = self.create_targets(
                                        self.fn_def, p.prompt)
            single_output: list[int] = []
            if i > 7:
                self._first_eight = False
                single_output = self.controller(targets, tokens)
            else:
                single_output = self.controller(targets, tokens + generated)
            generated += single_output
            self._start = False
        res = self.model.decode(generated)
        self.buid_output(res)
        return res

    def buid_output(self, output_text: str) -> None:
        with open(self.output_path, "w") as f:
            for e in output_text:
                f.write(e)
