from pydantic import BaseModel, ConfigDict, field_validator


class ProjectForm(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    name: str
    description: str = ""

    @field_validator("name")
    @classmethod
    def name_required(cls, value: str) -> str:
        if not value:
            raise ValueError("projects.nameRequired")
        return value[:120]
