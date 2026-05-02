from llm_sdk import Small_LLM_Model
import json

model = Small_LLM_Model()

# Load vocabulary
vocab_path = model.get_path_to_vocab_file()
with open(vocab_path) as f:
    vocab = json.load(f)

token_to_id = {k: int(v) for k, v in vocab.items()}
id_to_token = {int(v): k for k, v in vocab.items()}

init_prompt = "reverse the string -> `ossama`"

# Step 1: encode the prompt into token IDs
generated_ids = model.encode(init_prompt)[0].tolist()
print(f"Prompt tokens: {generated_ids}")
print(f"Prompt decoded: {[id_to_token.get(i, '?') for i in generated_ids]}")

# Step 2: generate 22 new tokens
for step in range(22):
    logits = model.get_logits_from_input_ids(generated_ids)

    # logits might be shape [vocab_size] or [1, seq_len, vocab_size]
    # if it's multi-dimensional, take the last token's logits:
    # logits = logits[-1]  # or logits[0, -1, :]

    best_id = int(max(range(len(logits)), key=lambda i: logits[i]))
    generated_ids.append(best_id)

    token_str = id_to_token.get(best_id, '<unknown>')
    print(f"Step {step:2d}: id={best_id:6d}  token='{token_str}'")

# Step 3: decode everything
print("\n--- Full output ---")
print(model.decode(generated_ids))
