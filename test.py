# from llm_sdk import Small_LLM_Model
# import json

# model = Small_LLM_Model()

# # Load vocabulary
# vocab_path = model.get_path_to_vocab_file()
# with open(vocab_path) as f:
#     vocab = json.load(f)

# token_to_id = {k: int(v) for k, v in vocab.items()}
# id_to_token = {int(v): k for k, v in vocab.items()}

# init_prompt = ['{','"', ":", ",", "}"]
# encode_result = []
# for i in init_prompt:
#     encode_result.append(model.encode(i)[0].tolist())

# print(f"Prompt tokens: {encode_result}")
# print(f"check prompt == encode res : {len(encode_result) == len(init_prompt)}")

l1 = ["1","2","3","4","5"]
l2 = ["22", "hello"]
l3 = ["55", "128"]
res = l1 + l2 + l3

print(res.count("22"))



