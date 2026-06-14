from llm_sdk import Small_LLM_Model
from pydantic import BaseModel, model_validator, PrivateAttr
from .logits_manager import LogitsManager
from .parser import PromptInput, FunctionDefinition
import json
import time

class Model(BaseModel):

    class Config:
        arbitrary_types_allowed = True

    model: Small_LLM_Model
    fn_def: list[FunctionDefinition]
    prompts: list[PromptInput]
    start: bool = True
    end: bool = False
    output_path: str

    _picked_fn_name: str = PrivateAttr(default="")
    _logits_manager: LogitsManager = PrivateAttr()
    _user_request: str = PrivateAttr(default="")

    @model_validator(mode="after")
    def set_data(self):
        self._logits_manager = LogitsManager(self.model)
        self.fn_def = [d.model_dump() for d in self.fn_def]
        return self

    def create_targets(self, data: dict, prompt: str)-> dict:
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
        for name in names:
            names_data[name] = self._encode(name)
        return {
            "prompt": prompt,
            "name": names_data,
            "parameters": (param_keys, param_values)
        }
    
    def _encode(self, data: str) -> list[int]:
        res = []
        res = self.model.encode(data)[0].tolist()
        return res

    def encode_names(self, data: list) -> set[int]:
        res = set()
        for e in data:
            for t in self.model.encode(e)[0].tolist():
                res.add(t)
        return res

    def prompt_builder(self) -> str:
        function_data = self.fn_def 
        fn_lines = []
        for i, fn in enumerate(function_data):
            params = ", ".join([
                f"{name}: {'float' if info['type'] == 'number' else info['type'][:3]}"
                for name, info in fn["parameters"].items()
            ])
            fn_lines.append(
                f"  {i}: {fn['description']} "
                f"[{fn['name']}({params})]"
            )
        fn_desc = "\n".join(fn_lines)

        return (
            f"Task: find the function ID that matches the request.\n"
            f"Rules:\n"
            f"1. Respect the float type.\n"
            f"2. Regular expressions must be perfectly complete .\n"
            f"3. Close all brackets/parentheses"
            f"4. Use actual punctuation symbols.\n\n"
            f"Available functions:\n{fn_desc}\n\n"
        )

    def inject_with_tokens(self, tokens, elements):
        if isinstance(elements[0], dict):
            start = time.perf_counter()
            ids_list = self._logits_manager.mask_name_logits(tokens, elements[0])
            end = time.perf_counter()
            print(f"\n\n mask_name_logits time: {end - start:.6f} seconds")
        else:
            ids_list = self._encode(elements)
        return ids_list

    def get_word(self, tokens, word_type, word, is_name):
        tmp_tokens = []
        tmp_tokens += self.inject_with_tokens(tokens, '"')
        if is_name:
            name_tokens = self.inject_with_tokens(tokens + tmp_tokens, [word])
            tmp_tokens += name_tokens
            self._picked_fn_name = self.model.decode(name_tokens)
        else:
            word = word.replace('\\', '\\\\')
            word = word.replace('"', '\\"')
            tmp_tokens += self.inject_with_tokens(tokens + tmp_tokens, word)
        tmp_tokens += self.inject_with_tokens(tokens + tmp_tokens, '"')
        if word_type == "key":
            tmp_tokens += self.inject_with_tokens(tokens + tmp_tokens, ':')
        elif word_type == "value":
            tmp_tokens += self.inject_with_tokens(tokens + tmp_tokens, ',')

        return tmp_tokens

    def get_brackets(self, tokens, position):
        tmp_tokens = []
        if position == "start":
            tmp_tokens = self.inject_with_tokens(tokens, '[')
            tmp_tokens += self.inject_with_tokens(tokens + tmp_tokens, '{')
        elif position == "end":
            tmp_tokens = self.inject_with_tokens(tokens, '}')
            tmp_tokens += self.inject_with_tokens(tokens + tmp_tokens, ']')
        elif position == "sep":
            tmp_tokens = self.inject_with_tokens(tokens, '}')
            tmp_tokens += self.inject_with_tokens(tokens + tmp_tokens, ',')
            tmp_tokens += self.inject_with_tokens(tokens + tmp_tokens, '{')

        return tmp_tokens
  
    def get_params(self, tokens, data):
        generated = []
        extracted_params = []
        picked_fn = {}
        for fn in data :
            if fn["name"] == self._picked_fn_name:
                picked_fn = fn
        
        if not picked_fn:
            generated += self.inject_with_tokens(tokens, '{')
            generated += self.get_word(tokens + generated, "key", "error", False)
            generated += self.get_word(tokens + generated, "value", "undifined function", False)
            generated += self.inject_with_tokens(tokens, '}')
            return generated
        params = picked_fn["parameters"]
        generated += self.inject_with_tokens(tokens, '{')
        c = 0
        self._logits_manager.user_request = self._user_request
        for k, v in params.items():
            generated += self.get_word(tokens + generated, "key", k, False)
            if v["type"] == "number":
                extracted_nbrs = self._logits_manager.mask_number_logits(
                    tokens + generated)
                extracted_params.append(self.model.decode(extracted_nbrs))
                generated += extracted_nbrs
            else:
                generated += self.inject_with_tokens(tokens, '"')
                extracted_str = self._logits_manager.mask_string_logits(tokens + generated)
                decoded_val = self.model.decode(extracted_str).strip().replace('"', "").replace("'", "")
                extracted_params.append(decoded_val)
                generated += extracted_str
                generated += self.inject_with_tokens(tokens, '"')
            c += 1
            if c < len(params.items()):
                generated += self.inject_with_tokens(tokens + generated, ',')
        generated += self.inject_with_tokens(tokens, '}')
        return generated

    def controller(self, targets, tokens):
        generated = []
        if self.start:
            generated += self.get_brackets(tokens, "start")
        for i in range(3):
            generated += self.get_word(tokens + generated, "key", list(targets.keys())[i], False)
            if i == 0:
                generated += self.get_word(tokens + generated, "value", list(targets.values())[i], False)
            elif i == 1:
                generated += self.get_word(tokens + generated, "value", list(targets.values())[i], True)
            else:
                generated += self.get_params(tokens + generated, self.fn_def)
        if self.end:
            generated += self.get_brackets(tokens + generated, "end")
        else:
            generated += self.get_brackets(tokens + generated, "sep")
        return generated

    def load_vocabulary(self) -> dict:
        vocab_path = self.model.get_path_to_vocab_file()
        with open(vocab_path) as f:
            vocab = json.load(f)
        return vocab

    def proess(self) -> str:
        generated: list[int] = []
        res = ""
        for i, p in enumerate(self.prompts):
            if i == len(self.prompts) - 1:
                self.end = True
            builded_prompt = self.prompt_builder()
            self._user_request = p.prompt
            tokens = self._encode(builded_prompt)
            targets = self.create_targets(self.fn_def, p.prompt)
            generated += self.controller(targets, tokens + generated)
            self.start = False
        res = self.model.decode(generated)
        self.buid_output(res)
        return res

    def buid_output(self, output_text: str):
        # end_line = ['{', '}', ',']
        with open(self.output_path, "w") as f:
            for e in output_text:
                f.write(e)
