"""Feedback and evaluation chain for scoring answers."""

from typing import List, Optional

from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field


class AnswerFeedback(BaseModel):
    """Structured feedback for a single answer."""

    score: int = Field(
        description="Score from 1-10 (1=poor, 10=excellent)",
        ge=1,
        le=10,
    )
    understanding: str = Field(
        description="Assessment of conceptual understanding"
    )
    communication: str = Field(
        description="How well they explained their answer"
    )
    strengths: List[str] = Field(
        description="Specific things the candidate did well"
    )
    improvements: List[str] = Field(
        description="Specific areas to improve"
    )
    follow_up_question: Optional[str] = Field(
        description="A follow-up question to probe deeper",
        default=None,
    )


class InterviewReport(BaseModel):
    """Final interview evaluation report."""

    overall_score: int = Field(ge=1, le=10)
    recommendation: str = Field(description="hire / maybe / no_hire")
    summary: str = Field(description="2-3 sentence overall assessment")
    technical_skills: int = Field(ge=1, le=10)
    communication_skills: int = Field(ge=1, le=10)
    problem_solving: int = Field(ge=1, le=10)
    strengths: List[str]
    areas_to_improve: List[str]
    suggested_topics_to_study: List[str]


def create_evaluator_chain(
    model: str = "gemini-3.5-flash-lite",
    temperature: float = 0.3,
):
    """Create an evaluation chain using PydanticOutputParser."""
    parser = PydanticOutputParser(pydantic_object=AnswerFeedback)

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """You are an expert interview evaluator.

Evaluate the candidate's answer to the given question.
Be specific and constructive in your feedback.

Question context: {question}
Position level: {level}

{format_instructions}
""",
        ),
        ("human", "Candidate's answer: {answer}"),
    ])

    llm = ChatGoogleGenerativeAI(model=model, temperature=temperature)
    chain = prompt | llm | parser
    return chain, parser


def create_evaluator_simple(
    model: str = "gemini-3.5-flash-lite",
    temperature: float = 0.3,
):
    """Create an evaluation chain using with_structured_output."""
    llm = ChatGoogleGenerativeAI(model=model, temperature=temperature)
    structured_llm = llm.with_structured_output(AnswerFeedback)

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """You are an expert interview evaluator.
Evaluate the candidate's answer to the given question.
Be specific and constructive in your feedback.

Question: {question}
Position level: {level}""",
        ),
        ("human", "{answer}"),
    ])

    return prompt | structured_llm


def create_report_generator(
    model: str = "gemini-3.5-flash-lite",
    temperature: float = 0.3,
):
    """Create a chain that generates the final structured interview report."""
    llm = ChatGoogleGenerativeAI(model=model, temperature=temperature)
    structured_llm = llm.with_structured_output(InterviewReport)

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """You are generating a final interview evaluation report.

Based on the interview transcript below, provide a comprehensive assessment.
Be fair, specific, and constructive.

Position: {position}
Level: {level}
Interview type: {interview_type}
""",
        ),
        (
            "human",
            """Interview transcript:
{transcript}

Individual question scores: {scores}

Generate the final report.""",
        ),
    ])

    return prompt | structured_llm


def safe_evaluate(
    evaluator,
    question: str,
    answer: str,
    level: str,
) -> AnswerFeedback:
    """Evaluate an answer with fallback handling for OutputParserException."""
    try:
        return evaluator.invoke({
            "question": question,
            "level": level,
            "answer": answer,
        })
    except OutputParserException:
        return AnswerFeedback(
            score=5,
            understanding="Could not evaluate - please try again",
            communication="N/A",
            strengths=["Answer was received"],
            improvements=["Please provide more detail"],
        )
