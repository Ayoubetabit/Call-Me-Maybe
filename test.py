from llm_sdk import Small_LLM_Model
import json

model = Small_LLM_Model()

#       ==> get vocabulary in json format <==

vocab_path = model.get_path_to_vocab_file()

with open(vocab_path) as f:
    vocab = json.load(f)

# original: token → id
token_to_id = {k: int(v) for k, v in vocab.items()}

# invert: id → token
id_to_token = {int(v): k for k, v in vocab.items()}


init_prompt = "reverse the string -> `ossama`"
prompt = [init_prompt]
for i in range(22):
    tokens = model.encode("".join(prompt))[0].tolist()

    logits = model.get_logits_from_input_ids(tokens)
    best_id = max(range(len(logits)), key=lambda i: logits[i])
    prompt.append(model.decode([best_id]))
    print("Token ID:", best_id)
# print("Token string:", id_to_token[best_id])
# print("Decoded:", model.decode([best_id]))

print("final result", " ".join(prompt))

