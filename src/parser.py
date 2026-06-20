import json
from typing import Any
from pydantic import BaseModel, Field, model_validator, ValidationError


class ParameterDefinition(BaseModel):
    """Validate function definition parameter data"""
    type: str

    @model_validator(mode="before")
    @classmethod
    def validate_type(cls, data: Any) -> Any:
        if isinstance(data, dict) and "type" in data.keys()\
                                  and isinstance(data["type"], str):
            data["type"] = data["type"].strip().lower()
        return data

    @model_validator(mode="after")
    def check_types(self) -> 'ParameterDefinition':
        types = ["number", "float",
                 "string", "boolean",
                 "integer", "object",
                 "array"]
        if self.type not in types:
            raise ValueError(
                f"Invalid type '{self.type}'. "
                f"Must be one of: {types}"
            )
        return self


class ReturnsDefinition(BaseModel):
    """Validate function definition return value"""
    type: str

    @model_validator(mode="before")
    @classmethod
    def validate_type(cls, data: Any) -> Any:
        if isinstance(data, dict) and "type" in data.keys()\
                                  and isinstance(data["type"], str):
            data["type"] = data["type"].strip().lower()
        return data

    @model_validator(mode="after")
    def check_types(self) -> 'ReturnsDefinition':
        types: list[str] = ["number", "float",
                            "string", "boolean",
                            "integer", "object",
                            "array", "none"]
        if self.type not in types:
            raise ValueError(
                f"Invalid type '{self.type}'. "
                f"Must be one of: {types}"
            )
        return self


class FunctionDefinition(BaseModel):
    """Validate function definition data"""

    name: str
    description: str
    parameters: dict[str, ParameterDefinition]
    returns: ReturnsDefinition

    @model_validator(mode="after")
    def check_data(self) -> 'FunctionDefinition':
        if not self.name.startswith("fn_"):
            raise ValueError("The function name "
                             f"'{self.name}' must start with 'fn_'")
        if not self.name.replace("_", "").isalnum():
            raise ValueError(
                f"Invalid function name '{self.name}'. "
                "Only letters, numbers, and underscores are allowed."
            )
        return self


class PromptInput(BaseModel):
    """validate one prompt"""

    prompt: str = Field(...)


class Parser(BaseModel):
    """Handles json loading and validating function
      definition data and prompts"""

    prompts_path: str
    functions_path: str

    def load_functions(self) -> list[dict[str, Any]]:
        try:
            with open(self.functions_path, "r") as f:
                data = json.load(f)

            return [
                FunctionDefinition.model_validate(fn).model_dump()
                for fn in data
                ]
        except FileNotFoundError:
            raise RuntimeError("Error: Could not find function definitions"
                               f" at {self.functions_path}")
        except json.JSONDecodeError:
            raise RuntimeError("Error: Invalid JSON format in"
                               f" {self.functions_path}")
        except ValidationError as e:
            raise RuntimeError("Validation Error in function"
                               f" definitions:\n{e.errors()[0]['msg']}")

    def load_prompts(self) -> list[PromptInput]:
        try:
            with open(self.prompts_path, "r") as f:
                data = json.load(f)

            return [
                PromptInput.model_validate(fn)
                for fn in data
            ]
        except FileNotFoundError:
            raise RuntimeError("Error: Could not find prompts file at "
                               f"{self.prompts_path}")
        except json.JSONDecodeError:
            raise RuntimeError("Error: Invalid JSON format in "
                               f"{self.prompts_path}")
        except ValidationError as e:
            raise RuntimeError("Validation Error in prompts:"
                               f"\n{e.errors()[0]['msg']}")
