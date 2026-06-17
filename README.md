*This project has been created as part of the 42 curriculum by atabit.*

# Call Me Maybe

## Description

Call Me Maybe is a function-calling system built around a small language model (Qwen3-0.6B).

The goal of the project is to convert natural language prompts into structured function calls. Instead of answering a question directly, the model identifies the appropriate function and extracts the required parameters according to the provided function definitions.

The project implements constrained decoding to ensure that all generated outputs are valid JSON and conform to the expected schema.

Example:

Input:

```json
{
  "prompt": "What is the sum of 2 and 3?"
}
```

Output:

```json
{
  "prompt": "What is the sum of 2 and 3?",
  "name": "fn_add_numbers",
  "parameters": {
    "a": 2.0,
    "b": 3.0
  }
}
```

---

## Features

- Natural language to function-call conversion
- Function selection using an LLM
- Parameter extraction and type validation
- Schema-constrained JSON generation
- Robust error handling
- Pydantic-based data validation
- Fully typed Python code

---

## Project Structure

```text
.
├── src/
│   ├── __main__.py
│   ├── logits_manager.py
│   ├── model.py
│   ├── parser.py
│   └── tools.py
│
├── llm_sdk/
├── data/
│   ├── input/
│   └── output/
├── pyproject.toml
├── uv.lock
├── Makefile
└── README.md
```

---

## Installation

Clone the repository and install dependencies:

```bash
make install
```

or

```bash
uv sync
```

---

## Usage

Run using default input/output files:

```bash
make run
```

or

```bash
uv run python -m src
```

Custom files:

```bash
uv run python -m src \
    --functions_definition data/input/function_definitions.json \
    --input data/input/function_calling_tests.json \
    --output data/output/function_calling_results.json
```

---

## Algorithm Explanation

### 1. Load Input Data

The application loads:

- Function definitions
- Test prompts

All files are validated and errors are handled gracefully.

### 2. Prompt Processing

Each prompt is sent to the language model.

The model is responsible for:

- Selecting the correct function
- Determining the required parameters

### 3. Constrained Decoding

Instead of allowing the model to generate arbitrary text, token generation is restricted to tokens that keep the output valid according to the expected JSON schema.

At every decoding step:

1. Logits are obtained from the model.
2. Invalid tokens are filtered out (by setting their scores to -inf).
3. Only schema-compliant tokens remain available.
4. The next token is selected.
5. The process repeats until generation is complete.

This guarantees valid JSON output.

### 4. Validation

Generated results are validated using Pydantic models before being written to the output file.

---

## Design Decisions

### Pydantic

Pydantic was used for:

- Input validation
- Output validation
- Type safety

### Separation of Concerns

The project is divided into independent components:

- File loading
- LLM interaction
- Decoding logic
- Validation
- Output generation

This improves maintainability and testing.

### Error Handling

The application never crashes on invalid input files and always provides meaningful error messages.

---

## Performance Analysis

### Accuracy

The model correctly identifies functions and extracts parameters for most prompts.

### Reliability

Constrained decoding guarantees:

- Valid JSON
- Correct schema structure
- Consistent output formatting

### Speed

The application processes all prompts within the required execution time on standard hardware.

---

## Challenges Faced

### Structured Generation

Small language models are not reliable when generating JSON directly.

The main challenge was ensuring that every generated output matched the required schema.

### Schema Enforcement

Maintaining schema validity during generation required restricting token selection according to the expected JSON structure.

### Error Recovery

Special attention was given to malformed JSON files, missing files, and invalid data.

---

## Testing Strategy

The implementation was tested using:

- Valid prompts
- Invalid prompts
- Missing input files
- Malformed JSON files
- Different function definitions
- Edge-case parameter values

Validation was performed using:

```bash
make lint
```

which runs:

```bash
flake8 .
mypy .
```

---

## Example

Input:

```json
{
  "prompt": "Greet John"
}
```

Output:

```json
{
  "prompt": "Greet John",
  "name": "fn_greet",
  "parameters": {
    "name": "John"
  }
}
```

---

## Resources

### Documentation

- https://docs.pydantic.dev
- https://docs.python.org/3
- https://platform.openai.com/docs/guides/function-calling
- https://en.wikipedia.org/wiki/Constrained_decoding

### AI Usage

AI tools were used for:

- Understanding constrained decoding concepts
- Reviewing implementation ideas
- Improving documentation

All code was reviewed, tested, and adapted before being included in the final project.