from pydantic import BaseModel, Field


class HMAIResponse(BaseModel):
    answer: str = Field(
        description="Final answer to the user's request."
    )

    tools_used: list[str] = Field(
        default_factory=list,
        description="Tools actually used to produce the answer."
    )

    sources: list[str] = Field(
        default_factory=list,
        description="Sources actually used to produce the answer."
    )