from llm_sdk import Small_LLM_Model
# from pydantic import BaseModel
from .decoder import Decoder
import json


def prompt_builder(function_data: dict, user_prompt:str) -> str:
    base_prompt = f"""# SYSTEM INSTRUCTIONS
            You are a precise function-calling assistant.
            Choose the correct function and parameters from the list below.

            # AVAILABLE FUNCTIONS
            {function_data}

            # USER REQUEST
            {user_prompt}
        """
    return base_prompt


class Model():
    
    def __init__(self, data, prompt):
        self.model: Small_LLM_Model = Small_LLM_Model()
        self.data: list[dict] = data
        self.init_prompt: str = prompt
        self.prompt: str = prompt_builder(self.data, self.init_prompt)
        self.json_elements = ['{', '"', '}', ':', ',']
        self.json_keys = ["prompt", "name", "parameters"]

    @staticmethod
    def convert_to_id(vocab) -> dict:
        return {k: int(v) for k, v in vocab.items()}

    @staticmethod
    def convert_to_token(vocab) -> dict:
        return {int(v): k for k, v in vocab.items()}

    @staticmethod
    def create_targets(data: dict):
        json_elements = ['{','"', ":", ",", "}"]
        keys = ["prompt", "name", "parameters"]
        param_keys = []
        names = []
        param_values = []

        for element in data:
            param_keys += [list(element["parameters"].keys())]
            for k, v in element.items():
                if k == "name":
                    names.append(v)
                if k == "parameters":
                    for _, pv in v.items():
                        param_values += pv.values()
        res = json_elements + keys + names + param_keys + param_values
        return " ".join(res)

    def load_vocabulary(self) -> dict:
        vocab_path = self.model.get_path_to_vocab_file()
        with open(vocab_path) as f:
            vocab = json.load(f)
        return vocab

    def _encode(self, string) -> list[int]:
        return self.model.encode(string)[0].tolist()

    def _get_logits(self, tokens: list[int]):
        return self.model.get_logits_from_input_ids(tokens)

    def proess(self) -> str:
        vocab: dict = self.load_vocabulary()
        token_to_id: dict = self.convert_to_id(vocab)
        id_to_token: dict = self.convert_to_token(vocab)
        tokens = self._encode(self.prompt)
        targets = self.create_targets(self.data)
        decoder = Decoder()

        for _ in range(10):
            logits = self._get_logits(tokens)
            logits_mask = decoder.mask_logits(logits, targets)
            best_id = logits.index(max(logits_mask))
            tokens.append(best_id)
            print("==========================")
        print(model.decode(tokens))


