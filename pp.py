import time
from llm_sdk import Small_LLM_Model
import json
import numpy as np

def ttt(vocab):
    
    for e in vocab.keys():
        pass

def main():
    model = Small_LLM_Model()
    vcb_path = model.get_path_to_vocab_file()
    data = {}
    with open(vcb_path) as f:
        data = json.load(f)
    test_p = "What is the sum of 265 and 345?"
    start = time.perf_counter()
    l = model.get_logits_from_input_ids(model.encode(test_p)[0].tolist())
    print(model.decode(np.argmax(l)))
    end = time.perf_counter()
    print(f"res => {end - start:.6f} sec")

main()
