from llm_sdk import Small_LLM_Model
import json
from pathlib import Path
from pydantic import BaseModel
from typing import Any


# ── Pydantic Models ──────────────────────────────────────────────────────────

class FunctionParameter(BaseModel):
    type: str


class FunctionDefinition(BaseModel):
    name: str
    description: str
    parameters: dict[str, FunctionParameter]
    returns: FunctionParameter


class FunctionCall(BaseModel):
    prompt: str
    name: str
    parameters: dict[str, Any]


# ── Data Loader ──────────────────────────────────────────────────────────────

def load_json_file(path: str) -> Any:
    """
    Load and parse a JSON file gracefully.
    Returns None if file is missing or invalid.
    """
    try:
        with open(path) as f:
            return json.load(f)
    except FileNotFoundError:
        print(f"ERROR: File not found: {path}")
        return None
    except json.JSONDecodeError as e:
        print(f"ERROR: Invalid JSON in {path}: {e}")
        return None


def load_functions(path: str) -> list[FunctionDefinition]:
    """Load function definitions from JSON file."""
    data = load_json_file(path)
    if data is None:
        return []
    try:
        return [FunctionDefinition(**fn) for fn in data]
    except Exception as e:
        print(f"ERROR: Invalid function definition format: {e}")
        return []


def load_prompts(path: str) -> list[str]:
    """Load prompts from JSON file, returns list of prompt strings."""
    data = load_json_file(path)
    if data is None:
        return []
    try:
        return [item["prompt"] for item in data]
    except (KeyError, TypeError) as e:
        print(f"ERROR: Invalid prompt format: {e}")
        return []


# ── Prompt Builder ───────────────────────────────────────────────────────────

def build_prompt(user_request: str, functions: list[FunctionDefinition]) -> str:
    """
    Inject function descriptions into prompt so the LLM
    understands the context before constrained decoding.

    The prompt ends with: 'Function name: "' so the next
    token the model generates is the start of a function name.
    This makes constrained decoding straightforward.
    """
    fn_lines = "\n".join([
        f"- {fn.name}: {fn.description}"
        for fn in functions
    ])

    return (
        f"You are a function calling assistant.\n"
        f"Available functions:\n"
        f"{fn_lines}\n\n"
        f"User request: {user_request}\n"
        f"Choose the correct function name: \""
    )


# ── LLM Wrapper Class ────────────────────────────────────────────────────────

class FunctionCallingModel:
    """
    Wraps Small_LLM_Model and adds everything needed
    for constrained decoding of function calls.
    """

    def __init__(
        self,
        functions_path: str = "data/input/functions_definition.json"
    ) -> None:
        print("Loading LLM model...")
        self._model = Small_LLM_Model()

        # load vocab
        vocab_path = self._model.get_path_to_vocab_file()
        with open(vocab_path) as f:
            vocab = json.load(f)
        self._id_to_token: dict[int, str] = {
            int(v): k for k, v in vocab.items()
        }
        self._token_to_id: dict[str, int] = {
            k: int(v) for k, v in vocab.items()
        }

        # load functions
        self._functions = load_functions(functions_path)
        if not self._functions:
            raise ValueError(f"No functions loaded from {functions_path}")

        # pre-compute token sequences for each function name
        # {"fn_add_numbers": [8822, 2891, 32964], ...}
        self._fn_token_sequences: dict[str, list[int]] = {
            fn.name: self.encode(fn.name)
            for fn in self._functions
        }
        print(f"Loaded {len(self._functions)} functions")
        print(f"Token sequences: {self._fn_token_sequences}")

    # ── Core LLM Methods ────────────────────────────────────────────────────

    def encode(self, text: str) -> list[int]:
        """Text → list of token IDs."""
        return self._model.encode(text).tolist()[0]

    def decode(self, ids: list[int]) -> str:
        """List of token IDs → text."""
        return self._model.decode(ids)

    def get_logits(self, input_ids: list[int]) -> list[float]:
        """Token IDs → logits over full vocabulary."""
        return self._model.get_logits_from_input_ids(input_ids)

    def token_to_string(self, token_id: int) -> str:
        """Get string representation of a token ID."""
        return self._id_to_token.get(token_id, "<unknown>")

    def string_to_token(self, token_str: str) -> int | None:
        """Get token ID for a string, None if not in vocab."""
        return self._token_to_id.get(token_str)

    # ── Constrained Decoding Helpers ────────────────────────────────────────

    def get_valid_next_fn_tokens(
        self,
        generated_fn_ids: list[int]
    ) -> set[int]:
        """
        Given token IDs generated so far for the function name,
        return set of valid next token IDs.

        Example:
            generated_fn_ids = [8822]        # 'fn'
            returns = {2891, 1889, 43277, 3062, 5228}
                       _add  _g  _reverse  _get  _sub
        """
        valid = set()
        pos = len(generated_fn_ids)

        for name, token_seq in self._fn_token_sequences.items():
            # does what we generated so far match this function?
            if generated_fn_ids == token_seq[:pos]:
                # yes → its next token is valid
                if pos < len(token_seq):
                    valid.add(token_seq[pos])

        return valid

    def mask_logits(
        self,
        logits: list[float],
        valid_ids: set[int]
    ) -> list[float]:
        """Set all invalid token logits to -infinity."""
        masked = [float('-inf')] * len(logits)
        for vid in valid_ids:
            if vid < len(logits):
                masked[vid] = logits[vid]
        return masked

    def pick_best(
        self,
        logits: list[float],
        valid_ids: set[int]
    ) -> int:
        """Return token ID with highest logit among valid ones."""
        return max(valid_ids, key=lambda i: logits[i])

    # ── Function Name Generation ─────────────────────────────────────────────

    def generate_function_name(self, prompt_ids: list[int]) -> str | None:
        """
        Constrained generation of function name.
        Returns chosen function name or None if failed.
        """
        current_ids = prompt_ids.copy()
        generated_fn_ids: list[int] = []

        for step in range(30):
            logits = self.get_logits(current_ids)
            valid_ids = self.get_valid_next_fn_tokens(generated_fn_ids)

            if not valid_ids:
                print(f"  ERROR: no valid tokens at step {step}")
                return None

            best_id = self.pick_best(logits, valid_ids)
            best_token = self.token_to_string(best_id)
            print(f"  step {step}: valid={[self.token_to_string(i) for i in valid_ids]} → picked='{best_token}'")

            current_ids.append(best_id)
            generated_fn_ids.append(best_id)

            # check if we completed a full function name
            for name, token_seq in self._fn_token_sequences.items():
                if generated_fn_ids == token_seq:
                    print(f"  ✅ chosen function: '{name}'")
                    return name

        return None

    # ── Main Entry Point ─────────────────────────────────────────────────────

    def process_prompt(self, user_prompt: str) -> FunctionCall | None:
        """
        Full pipeline for one prompt:
        1. build prompt with function context
        2. encode it
        3. generate function name with constrained decoding
        4. return FunctionCall (parameters extraction coming next)
        """
        # step 1: build prompt with injected context
        full_prompt = build_prompt(user_prompt, self._functions)
        print(f"\nPrompt:\n{full_prompt}")

        # step 2: encode
        prompt_ids = self.encode(full_prompt)
        print(f"Encoded to {len(prompt_ids)} tokens")

        # step 3: generate function name (constrained)
        fn_name = self.generate_function_name(prompt_ids)
        if fn_name is None:
            print(f"  ERROR: could not determine function for: {user_prompt}")
            return None

        # step 4: build result (parameters = {} for now, next step)
        return FunctionCall(
            prompt=user_prompt,
            name=fn_name,
            parameters={}   # ← we will fill this next
        )


# ── Main Loop ────────────────────────────────────────────────────────────────

def main() -> None:
    # load prompts
    prompts = load_prompts("data/input/function_calling_tests.json")
    if not prompts:
        print("No prompts loaded, exiting.")
        return

    # init model (loads LLM + vocab + functions)
    caller = FunctionCallingModel(
        functions_path="data/input/functions_definition.json"
    )

    results: list[FunctionCall] = []

    # process each prompt
    for i, prompt in enumerate(prompts):
        print(f"\n{'='*50}")
        print(f"Prompt {i+1}/{len(prompts)}: {prompt}")
        print('='*50)

        result = caller.process_prompt(prompt)
        if result:
            results.append(result)
            print(f"Result: {result.model_dump()}")

    # save output
    output_path = Path("data/output/function_calls.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump([r.model_dump() for r in results], f, indent=2)

    print(f"\n✅ Saved {len(results)} results to {output_path}")


if __name__ == "__main__":
    main()