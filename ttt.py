from llm_sdk import Small_LLM_Model
import json
import math


class LogitsManager():
    def __init__(self, model):
        self.model: Small_LLM_Model = model
        with open(model.get_path_to_vocab_file()) as f:
            self.vocab = json.load(f)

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


    def mask_number_logits(self, tokens, targets):
        tokens_copy = tokens.copy()
        best_ids = []
        targets.add(220)
        for _ in range(10):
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
            best_ids.append(best_id)
            tokens_copy.append(best_id)
        return best_ids

    def mask_string_logits(self, tokens):
        tokens_copy = tokens.copy()
        best_ids = []
        for _ in range(40):
            logits = self._get_logits(tokens_copy)
            masked_logits = logits.copy()
            for t in [1, 6]:
                if t < len(logits):
                    masked_logits[t] = -math.inf
            best_id = masked_logits.index(max(masked_logits))
            token_str = self.model.decode(best_id)
            stop_chars = ["\n", "\t","\"","\r", "}"]
            if any(c in token_str for c in stop_chars) or not token_str:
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
            
    
    def buid_output(self, tokens: list):
        with open("data/output/function_calls.json") as f:
            for e in tokens:
                f.write(self.vocab[e])


def prompt_builder(function_data: list[dict], user_prompt: str) -> str:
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
        f"Task: find the function ID that matches the request.\n\n"
        f"Available functions:\n{fn_desc}\n\n"
        f"Request: \"{user_prompt}\"\n\n"
        f"Think: which function description best matches the request?\n"
        f"Answer with only the function ID number: "
    )


class Model():
    
    def __init__(self, data, prompt, model):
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
    
    def _get_logits(self, tokens: list[int]):
        return self.model.get_logits_from_input_ids(tokens)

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
        for k, v in params.items():
            generated += self.get_word(tokens + generated, "key", k, False)
            if v["type"] == "number":
                start = time.perf_counter()
                extracted_nbrs = self.logits_manager.mask_number_logits(
                    tokens + generated,
                    self.number_ids)
                end = time.perf_counter()
                print(f"\n\n mask_number_logits time: {end - start:.6f} seconds")
                extracted_params.append(self.model.decode(extracted_nbrs))
                generated += extracted_nbrs
            else:
                generated += self.inject_with_tokens(tokens, '"')
                start = time.perf_counter()
                extracted_str = self.logits_manager.mask_string_logits(tokens + generated)
                end = time.perf_counter()
                print(f"\n\n mask_string_logits time: {end - start:.6f} seconds")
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
            self.prompt = prompt_builder(self.data, p["prompt"])
            self.user_request = p["prompt"]
            tokens = self._encode(self.prompt)
            targets = self.create_targets(self.data, p["prompt"])
            generated += self.controller(targets, tokens + generated)
            self.start = False
            # print("...")
        print(self.model.decode(generated))
    # def proess(self) -> str:
    #     for i, p in enumerate(self.init_prompt):
    #         if i == len(self.init_prompt) - 1:
    #             self.end = True
    #         self.user_request = p["prompt"]
    #         self.prompt = prompt_builder(self.data)
    #         tokens = self._encode(self.prompt)
    #         targets = self.create_targets(self.data, p["prompt"])
    #         generated = self.controller(targets, tokens)
    #         self.start = False
    #         print(self.model.decode(generated))

import time
def main():

    function_definition = [
          {
            "name": "fn_add_numbers",
            "description": "Add two numbers together and return their sum.",
            "parameters": {
              "a": {
                "type": "number"
              },
              "b": {
                "type": "number"
              }
            },
            "returns": {
              "type": "number"
            }
          },
          {
            "name": "fn_greet",
            "description": "Generate a greeting message for a person by name.",
            "parameters": {
              "name": {
                "type": "string"
              }
            },
            "returns": {
              "type": "string"
            }
          },
          {
            "name": "fn_add_string",
            "description": "Add two string together and return their sum.",
            "parameters": {
              "a": {
                "type": "string"
              },
              "b": {
                "type": "string"
              }
            },
            "returns": {
              "type": "string"
            }
          },
          {
            "name": "fn_reverse_string",
            "description": "Reverse a string and return the reversed result.",
            "parameters": {
              "s": {
                "type": "string"
              }
            },
            "returns": {
              "type": "string"
            }
          },
          {
            "name": "fn_get_square_root",
            "description": "Calculate the square root of a number.",
            "parameters": {
              "a": {
                "type": "number"
              }
            },
            "returns": {
              "type": "number"
           }
          },
           {
                "name": "fn_substitute_string_with_regex",
                "description": "Replace all occurrences matching a regex pattern in a string.",
                "parameters": {
                  "source_string": {
                    "type": "string"
                  },
                  "regex": {
                    "type": "string"
                  },
                  "replacement": {
                    "type": "string"
                  }
                },
                "returns": {
                  "type": "string"
            }
          }
    ]

    
    function_calling = [
          {
            "prompt": "What is the sum of 2 and 3?"
          },
          {
            "prompt": "What is the sum of 5 and 9?"
          },
          {
            "prompt": "Greet shrek"
          },
          {
            "prompt": "Greet john"
          },
          {
            "prompt": "Reverse the string 'hello'"
          },
          {
            "prompt": "Reverse the string 'world'"
          },
          {
            "prompt": "What is the square root of 16?"
          },
          {
            "prompt": "Calculate the square root of 144"
          },
          {
            "prompt": "Replace all numbers in \"Hello 34 I'm 233 years old\" with NUMBERS"
          },
          {
            "prompt": "Replace all vowels in 'Programming is very fun' with asterisks"
          },
          {
            "prompt": "Substitute the word 'cat' with 'dog' in 'The cat sat on the mat with another cat'"
          }
    ]
    model = Model(
        function_definition,
        function_calling,
        Small_LLM_Model()
    )
    print("-------------------------")
    start = time.perf_counter()
    model.proess()
    end = time.perf_counter()
    print(f"\n\n Execution time: {end - start:.6f} seconds")

main()
