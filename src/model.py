from llm_sdk import Small_LLM_Model
from pydantic import BaseModel, model_validator, PrivateAttr
from .logits_manager import LogitsManager
from .parser import PromptInput, FunctionDefinition
import json

class Model(BaseModel):

    class Config:
        arbitrary_types_allowed = True

    model: Small_LLM_Model
    fn_def: list[FunctionDefinition]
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
        self.fn_def = [d.model_dump() for d in self.fn_def]
        return self

    def create_targets(self, data: dict, prompt: str) -> dict:
        param_keys = []
        names = []
        param_values = []

        for element in data:
            param_keys += list(element["parameters"].keys())
            for k, v in element.items():
                if k == "name":
                    names.append(v)
                if k == "parameters":
                    for _, pv in v.items():
                        param_values += pv.values()

        names_data = {
            "names_list" : names,
        }
        return {
            "prompt": prompt,
            "name": names_data,
            "parameters": (param_keys, param_values)
        }
    
    def _encode(self, string: str) -> list[int]:
        res = []
        res = self.model.encode(string)[0].tolist()
        return res

    def prompt_builder(self) -> str:
        function_data: dict = self.fn_def 
        fn_lines: list[str] = []
        for i, fn in enumerate(function_data):
            params: str = ", ".join([
                f"{name}: {'float' if info['type'] == 'number' else info['type'][:3]}"
                for name, info in fn["parameters"].items()
            ])
            fn_lines.append(
                f"  {i}: {fn['description']} "
                f"[{fn['name']}({params})]"
            )
        fn_desc: str = "\n".join(fn_lines)

        # return (
        #     f"Task: find the function ID that matches the request.\n"
        #     f"Rules:\n"
        #     f"1. Respect the float type.\n"
        #     f"2. Regular expressions must be perfectly complete .\n"
        #     f"3. Close all brackets/parentheses"
        #     f"4. Use actual punctuation symbols.\n\n"
        #     f"Available functions:\n{fn_desc}\n\n"
        # )
        return (
            
            f"Task: find the function ID that matches the request.\n"
            f"Rules:\n"
            f"1. Respect the float type.\n"
            f"2. Regular expressions must be perfectly complete.\n"
            f"3. Close all brackets/parentheses.\n" 
            f"4. When a parameter represents a replacement character or symbol,\
             output the literal symbol itself, not its verbal description.\n\n"
            f"Available functions:\n{fn_desc}\n\n"
        )

    def get_word(self, tokens: list[int], word_type: str,
                 word: dict | str, is_name) -> list[int]:
        tmp_tokens: list[int] = []
        tmp_tokens += self._encode("\"")
        if is_name:
            name_tokens: list[int] = self._logits_manager.mask_name_logits(
                tokens + tmp_tokens,
                word
                )
            tmp_tokens += name_tokens
            self._picked_fn_name = self.model.decode(name_tokens)
        elif isinstance(word, str):
            word = word.replace('\\', '\\\\')
            word = word.replace('"', '\\"')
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
  
    def get_params(self, tokens, data) -> list[int]:
        generated: list[int] = []
        picked_fn: dict = {}
        for fn in data :
            if fn["name"] == self._picked_fn_name:
                picked_fn = fn
        if not picked_fn:
            generated += self._encode('{')
            generated += self.get_word(tokens + generated,\
                                        "key", "error", False)
            generated += self._encode( "\"Unknown parameters\"}")
            return generated
        params: dict = picked_fn["parameters"]
        generated += self._encode('{')
        c = 0
        self._logits_manager.user_request = self._user_request
        for k, v in params.items():
            generated += self.get_word(tokens + generated, "key", k, False)
            if v["type"] == "number":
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

    def controller(self, targets: dict[str,\
                    str | list[str] | tuple[list[str]]], tokens) -> list[int]:
        generated: list[int] = []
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
                                        "value", list(targets.values())[i], False)
            elif i == 1:
                generated += self.get_word(tokens_copy + generated, "value",
                                           list(targets.values())[i], True)
            else:
                generated += self.get_params(tokens_copy + generated, self.fn_def)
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
            builded_prompt = self.prompt_builder()
            self._user_request = p.prompt
            tokens = self._encode(builded_prompt)
            targets = self.create_targets(self.fn_def, p.prompt)
            if i > 7:
                self._first_eight = False
                x = self.controller(targets, tokens)
            else:
                x = self.controller(targets, tokens + generated)
            generated += x
            self._start = False
        res = self.model.decode(generated)
        self.buid_output(res)
        return res

    def buid_output(self, output_text: str) -> None:
        with open(self.output_path, "w") as f:
            for e in output_text:
                f.write(e)