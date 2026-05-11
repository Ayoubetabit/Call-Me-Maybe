from ..llm_sdk import Small_LLM_Model
import json


def prompt_builder(function_data: dict, user_prompt:str) -> str:
    init_prompt = f"""# SYSTEM INSTRUCTIONS
            You are a precise function-calling assistant.
            Choose the correct function and parameters from the list below.

            # AVAILABLE FUNCTIONS
            {function_data}

            # USER REQUEST
            {user_prompt}
        """
    return init_prompt

class Model:
    def __init__(self):
        self.model = Small_LLM_Model()
        self.prompt = ""
        self.vocab = self.load_vocabulary()
        self.token_to_id = self.convert_to_id(self.vocab)
        self.id_to_token = self.convert_to_token(self.vocab)

    @staticmethod
    def convert_to_id(vocab) -> dict:
        return {k: int(v) for k, v in vocab.items()}
    
    @staticmethod
    def convert_to_token(vocab) -> dict:
        return {int(v): k for k, v in vocab.items()}

    def load_vocabulary(self) -> dict:
        vocab_path = self.model.get_path_to_vocab_file()
        with open(vocab_path) as f:
            vocab = json.load(f)
        return vocab

    def _encode(self, string) -> list[int]:
        return self.model.encode(string)

    def _get_logits(self, tokens: list[int]):
        return self.model.get_logits_from_input_ids(tokens)

    def proess(self, base_prompt: str) -> str:
        self.prompt = base_prompt
        tokens = self._encode(self.prompt)
        trigger = True
        while(trigger):
            logits = self._get_logits(tokens)
            


