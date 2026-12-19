from pydantic import BaseModel, Field

class User(BaseModel):
    id: int
    age: int = Field(ge=0, le=80)
    name: str = Field(min_length=2, max_length=50, description='the user full name', examples=['Hossein', 'Alices'])

user = User(
    id=1,
    age=26,
    name= 'Hossein',
)

print(user)

