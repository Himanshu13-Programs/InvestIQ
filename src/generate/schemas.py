from pydantic import BaseModel, Field


class Citation(BaseModel):
    fund: str = Field(default="", description="Mutual fund name from the context header.")
    source_file: str = Field(description="Exact filename from the context header.")
    doc_type: str = Field(description="Document type (SID, factsheet, or portfolio).")
    as_on_date: str = Field(description="As-on date from the context header (YYYY-MM-DD).")
    location: str = Field(description="Exact page or sheet/row location from the context header.")


class GeneratedAnswer(BaseModel):
    answer: str = Field(
        description=(
            "Grounded answer using only the provided context. "
            "If the context does not contain the answer, respond with "
            "'Not found in the provided documents.'"
        )
    )
    answerable: bool = Field(
        description="True if the provided context contains enough information to answer; False otherwise."
    )
    citations: list[Citation] = Field(
        default_factory=list,
        description="Sources from the provided context used to support the answer.",
    )


class RAGResponse(BaseModel):
    question: str
    answer: str
    answerable: bool
    citations: list[Citation] = Field(default_factory=list)
    retrieved: list[dict] = Field(default_factory=list)
    model: str
    latency_ms: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
