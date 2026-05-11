from .model import Model
from pydantic import BaseModel

class Decoder(BaseModel):
    model: Model = Model()
    vocabulary: dict = model.vocab
    def mask_logits(self, logits: list[float], target:str):
        id = -1
        logits_copy: list[float] = sorted(logits, reverse=True)
        for e in logits_copy:
            if self.vocabulary[logits.index(e)] == target:
                id = logits.index(e)

        return id


