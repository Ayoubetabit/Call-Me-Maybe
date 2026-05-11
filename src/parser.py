from pydantic import BaseModel, Field, model_validator 




class ParameterDefinition(BaseModel):
    type: str
    
    @model_validator(mode="before")
    def normalize_type(cls, data):
        if isinstance(data, dict) and "type" in data and isinstance(data["type"]):
            data["type"] = data["type"].strip().lower()
        return data

    @model_validator(mode="after")
    def check_type(self):
        allowed = {"number", "string", "boolean", "integer"}
        if self.type not in allowed:
            raise ValueError(
                f"Invalid type '{self.type}'. "
                f"Must be one of: {allowed}"
            )
        return self

class FunctionDefinition(BaseModel):
    name:str = Field(...)
    description:str = Field(...)
    parameters:dict[ParameterDefinition] = Field(...)
    returns:dict[ParameterDefinition] = Field(...)


    @model_validator(mode="after")
    def _check_data(self):
        if not self.name.startswith("fn_"):
            raise ValueError("The function name must start with 'fn_'")
        if self.name.split("_")[1] == "add" and \
            len(self.parameters) < 2:
            raise ValueError("Must be more than 1 parameter in add functions")
        if self.

