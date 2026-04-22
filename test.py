from llm_sdk import Small_LLM_Model

model = Small_LLM_Model()

tokens = model.encode("Hello")
print(tokens)

logits = model.get_logits_from_input_ids(tokens[0].tolist())
print(len(logits))
