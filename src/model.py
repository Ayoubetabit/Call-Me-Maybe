from llm_sdk import Small_LLM_Model
# from pydantic import BaseModel
from .logits_manager import LogitsManager
import json
import time

class Model():
    
    def __init__(self, data, prompt, model, output):
        self.model: Small_LLM_Model = model
        self.vocab: dict = self.load_vocabulary()
        self.id_to_token: dict = self.convert_to_token(self.vocab)
        self.data: list[dict] = data
        self.init_prompt: str = prompt
        self.user_request : str
        self.logits_manager = LogitsManager(model)
        self.start = True
        self.end = False
        self.picked_fn_name = ""
        self.number_ids = self._build_number_ids()
        self.output_path = output

    @staticmethod
    def convert_to_token(vocab) -> dict:
        return {int(v): k for k, v in vocab.items()}

    def create_targets(self, data: dict, prompt):
        keys = ["prompt", "name", "parameters"]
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
            names_data[name] = self.model.encode(name)[0].tolist()
        return {
            "prompt": prompt,
            "name": names_data,
            "parameters": (param_keys, param_values)
        }

    def prompt_builder(self, user_prompt: str) -> str:
        function_data = self.data 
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
        # return (
        #     f"Task: find the function ID that matches the request.\n"
        #     f"Rules:\n"
        #     "1. Respect the float type.\n"
        #     f"2. Regular expressions must be perfectly complete. Always close all brackets/parentheses (e.g., '[a-z]+' or '([0-9]+)').\n"
        #     f"3. Use actual punctuation symbols do not write the word.\n\n"
        #     f"Available functions:\n{fn_desc}\n\n"
        #     # f"Request: \"{user_prompt}\"\n\n"
        #     # f"Think: which function description best matches the request?\n"
        #     # f"Answer with only the function ID number: "
        # )

    def decoder(self, tokens: list[int] | int) -> list:
        if isinstance(tokens, int):
            tokens = [tokens]

        res = []
        for e in tokens:
            res.append(self.id_to_token[e])
        return res

    def _build_number_ids(self) -> set[int]:
        result = set()
        valid_chars = '0123456789.-},"'
        for e in valid_chars:
            if e in self.vocab.keys():
                result.add(int(self.vocab[e]))
        return result

    def inject_with_tokens(self, tokens, elements):
        if isinstance(elements[0], dict):
            start = time.perf_counter()
            ids_list = self.logits_manager.mask_name_logits(tokens, elements[0])
            end = time.perf_counter()
            print(f"\n\n mask_name_logits time: {end - start:.6f} seconds")
        else:
            ids_list = self.model.encode(elements)[0].tolist()
        return ids_list

    def get_word(self, tokens, word_type, word, is_name):
        tmp_tokens = []
        tmp_tokens += self.inject_with_tokens(tokens, '"')
        if is_name:
            name_tokens = self.inject_with_tokens(tokens + tmp_tokens, [word])
            tmp_tokens += name_tokens
            self.picked_fn_name = "".join(self.decoder(name_tokens))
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
            if fn["name"] == self.picked_fn_name:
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
        self.logits_manager.user_request = self.user_request
        for k, v in params.items():
            generated += self.get_word(tokens + generated, "key", k, False)
            if v["type"] == "number":
                extracted_nbrs = self.logits_manager.mask_number_logits(
                    tokens + generated,
                    self.number_ids)
                extracted_params.append(self.model.decode(extracted_nbrs))
                generated += extracted_nbrs
            else:
                generated += self.inject_with_tokens(tokens, '"')
                extracted_str = self.logits_manager.mask_string_logits(tokens + generated)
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
                generated += self.get_params(tokens + generated, self.data)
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

    def _encode(self, elements) -> list[int]:
        if isinstance(elements, str):
            return self.model.encode(elements)[0].tolist()
        elif isinstance(elements, list):
            result = []
            for e in elements:
                result.append(self.model.encode(e)[0].tolist())
            return result

    def proess(self) -> str:
        generated = []
        for i, p in enumerate(self.init_prompt):
            if i == len(self.init_prompt) - 1:
                self.end = True
            self.prompt = self.prompt_builder(p.prompt)
            self.user_request = p.prompt
            tokens = self._encode(self.prompt)
            targets = self.create_targets(self.data, p.prompt)
            generated += self.controller(targets, tokens + generated)
            self.start = False
        self.buid_output(self.model.decode(generated))

    def buid_output(self, output_text: str):
        end_line = ['{', '}', ',']
        with open(self.output_path, "w") as f:
            for e in output_text:
                f.write(e)
                # if e in end_line:
                #     f.write("\n")
