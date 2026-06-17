from .model import Model
import argparse
from llm_sdk import Small_LLM_Model
import time
from .parser import Parser
import sys


def main() -> None:
    try:
        parser = argparse.ArgumentParser(
            prog="Call me Maybe"
        )

        parser.add_argument("--functions_definition",
                            default="data/input/functions_definition.json")
        parser.add_argument("--input",
                            default="data/input/function_calling_tests.json")
        parser.add_argument("--output",
                            default="data/output/function_calls.json")

        args = parser.parse_args()
        fn_path = args.functions_definition
        pr_path = args.input
        out_path = args.output
        data_validator = Parser(functions_path=fn_path, prompts_path=pr_path)
        functions = data_validator.load_functions()
        prompt_list = data_validator.load_prompts()

        print(f"Successfully loaded {len(functions)}\
               functions and {len(prompt_list)} prompts!")
    except RuntimeError as e:
        print(e, file=sys.stderr)
        sys.exit(1)
    llm = Small_LLM_Model()
    model = Model(
        fn_def=functions,
        prompts=prompt_list,
        model=llm,
        output_path=out_path
    )
    start = time.perf_counter()
    try:
        model.proess()
    except Exception as e:
        print(e, file=sys.stderr)
        sys.exit(1)
    end = time.perf_counter()
    print(f"\n\n Execution time: {end - start:.6f} seconds")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt as e:
        print(e, file=sys.stderr)
        sys.exit(1)
