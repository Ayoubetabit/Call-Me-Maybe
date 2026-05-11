from pydantic import BaseModel

class User(BaseModel):
    id: int
    name: str
    signup_ts: str | None = None

# Raw JSON string
raw_json = '{"id": 123, "name": "John Doe"}'

# Direct parsing and validation
user = User.model_validate_json(raw_json)
print(user.name)