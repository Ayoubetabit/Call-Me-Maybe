import json
from .model import Model



# def build_prompt(user_request: str, functions: list[FunctionDefinition]) -> str:
#     """
#     Inject function descriptions into prompt so the LLM
#     understands the context before constrained decoding.

#     The prompt ends with: 'Function name: "' so the next
#     token the model generates is the start of a function name.
#     This makes constrained decoding straightforward.
#     """
#     fn_lines = "\n".join([
#         f"- {fn.name}: {fn.description}"
#         for fn in functions
#     ])

#     return (
#         f"You are a function calling assistant.\n"
#         f"Available functions:\n"
#         f"{fn_lines}\n\n"
#         f"User request: {user_request}\n"
#         f"Choose the correct function name: \""
#     )


def main():
    with open("data/input/function_calling_tests.json") as f:
        function_calling = json.load(f)

    with open("data/input/functions_definition.json") as f:
        function_definition = json.load(f)

    model = Model(
        function_definition,
        function_calling[0]["prompt"]
    )
    model.proess()

main()