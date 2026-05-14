from .model import Model
from pydantic import BaseModel

class Decoder(BaseModel):
    model: Model = Model()
    vocabulary: dict = model.vocab
    def mask_logits(self, logits: list[float], target:list[str]):
        logits_copy: list[float] = [float("-inf")] * len(logits)
        for i in range(len(logits_copy)):
            if i in target:
                logits_copy[i] = logits[i]
        return logits_copy

    def create_target(self, data: dict):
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
        return {
            "json": json_elements,
            "keys": keys,
            "names": names,
            "param_keys": param_keys,
            "param_values": param_values
        }



        
