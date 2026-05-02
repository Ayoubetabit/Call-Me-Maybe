from llm_sdk import Small_LLM_Model
import json

model = Small_LLM_Model()

# load vocab
vocab_path = model.get_path_to_vocab_file()
with open(vocab_path) as f:
    vocab = json.load(f)

# vocab is: {"token_string": id, ...}
# example entries:
# {"fn_": 1234, "add": 5678, "{": 90, "}": 91, '"': 92, ...}

id_to_token = {int(v): k for k, v in vocab.items()}
token_to_id = {k: int(v) for k, v in vocab.items()}

# let's see what tokens exist for our function names
fn_name = "fn_add_numbers"
print("Tokens that start with 'fn_':")
for token_str, token_id in token_to_id.items():
    if token_str.startswith("_rev") or "_rev" in token_str:
        print(f"  '{token_str}' → {token_id}")