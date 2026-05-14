import json

with open("data/input/functions_definition.json") as f:
    data1 = json.load(f)


# data = {
#     f"func_{i}" : e for i, e in enumerate(data1)
# }

# print(data)
json = ['{','"', ":", ",", "}"]
keys = ["prompt", "name", "parameters"]
param_keys = []

names = []
param_values = []
for element in data1:
    param_keys += [list(element["parameters"].keys())]
    for k, v in element.items():
        if k == "name":
            names.append(v)
        if k == "parameters":
            for _, pv in v.items():
                param_values += pv.values()

print(f"json: {json}\n keys: {keys}\n names: {names} \n "
      f"param keys: {param_keys} \n params values: {param_values}")
