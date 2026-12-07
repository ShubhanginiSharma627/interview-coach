"""RAG chain for generating job-specific interview questions."""

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI


def format_docs(docs) -> str:
    """Format retrieved documents for the prompt."""
    return "\n\n".join(doc.page_content for doc in docs)


def create_question_generator(
    retriever,
    model: str = "gemini-3.5-flash-lite",
    temperature: float = 0.7,
):
    """Create a RAG chain for generating interview questions."""
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """You are an expert technical interviewer.

Generate a relevant interview question based on the job requirements below.
The question should:
- Test specific skills mentioned in the job description
- Be appropriate for the candidate's level
- Be clear and focused on one topic

Job Requirements Context:
{context}

Candidate Resume Context:
{resume_context}
""",
        ),
        (
            "human",
            """Generate a {difficulty} level question about {topic}.

Previous questions asked: {previous_questions}

Ensure this question is different from previous ones.""",
        ),
    ])

    llm = ChatGoogleGenerativeAI(model=model, temperature=temperature)

    chain = (
        {
            "context": lambda x: format_docs(retriever.invoke(x["topic"])),
            "resume_context": lambda x: x.get("resume_context", "Not provided"),
            "difficulty": lambda x: x["difficulty"],
            "topic": lambda x: x["topic"],
            "previous_questions": lambda x: x.get("previous_questions", "None"),
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    return chain
