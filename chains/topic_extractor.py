"""Extract structured interview topics from a job description."""

from typing import List

from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field


class InterviewTopics(BaseModel):
    """Topics to cover in the interview."""

    must_have: List[str] = Field(description="Required skills to assess")
    nice_to_have: List[str] = Field(description="Optional skills to assess")
    soft_skills: List[str] = Field(description="Soft skills to evaluate")


def create_topic_extractor(
    model: str = "gemini-3.5-flash-lite",
    temperature: float = 0,
):
    """Create a structured-output chain to extract topics from a job description."""
    llm = ChatGoogleGenerativeAI(model=model, temperature=temperature)
    return llm.with_structured_output(InterviewTopics)
