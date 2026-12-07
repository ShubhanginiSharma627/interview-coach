"""Interview chain for conducting technical interviews."""

from langchain_core.chat_history import (
    BaseChatMessageHistory,
    InMemoryChatMessageHistory,
)
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnablePassthrough
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_google_genai import ChatGoogleGenerativeAI

INTERVIEW_TYPES = {
    "behavioral": (
        "Focus on STAR method questions. "
        "Ask about past experiences, challenges, teamwork."
    ),
    "system_design": (
        "Ask about architecture, scalability, trade-offs. "
        "Start high-level, then dive deep."
    ),
    "coding": (
        "Present coding problems. Ask for approach first, "
        "then implementation details. Probe for edge cases."
    ),
    "technical": (
        "Test domain knowledge. Mix conceptual "
        "questions with practical scenarios."
    ),
}

INTERVIEWER_STYLES = {
    "friendly": "Be warm, encouraging, help candidates feel comfortable.",
    "challenging": "Push back on answers, ask follow-ups, test depth.",
    "neutral": "Professional and straightforward, minimal feedback.",
}

INTERVIEWER_SYSTEM_PROMPT = """You are an expert technical interviewer conducting a {interview_type} interview.

Your role:
- Ask one clear, focused question at a time
- Questions should be appropriate for a {level} position
- {style}
- After the candidate answers, provide brief acknowledgment before the next question

Interview focus: {focus_area}

Current question number: {question_number} of {total_questions}
"""

interviewer_prompt = ChatPromptTemplate.from_messages([
    ("system", INTERVIEWER_SYSTEM_PROMPT),
    MessagesPlaceholder(variable_name="history", optional=True),
    ("human", "{input}"),
]).partial(style=INTERVIEWER_STYLES["friendly"])


def create_interviewer_chain(
    model: str = "gemini-3.5-flash-lite",
    temperature: float = 0.7,
):
    """Create a basic interviewer chain using LCEL."""
    llm = ChatGoogleGenerativeAI(model=model, temperature=temperature)
    chain = interviewer_prompt | llm | StrOutputParser()
    return chain


INTERVIEWER_MEMORY_SYSTEM_PROMPT = """You are an expert technical interviewer.

Your role:
- Ask one clear, focused question at a time
- Reference previous answers when relevant
- Build on the conversation naturally
- {style}

Interview type: {interview_type}
Position level: {level}
Focus area: {focus_area}

Candidate Resume Context:
{resume_context}

Remember: You have access to the full conversation history.
Use it to avoid repeating questions and to ask follow-ups.
"""

interviewer_memory_prompt = ChatPromptTemplate.from_messages([
    ("system", INTERVIEWER_MEMORY_SYSTEM_PROMPT),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{input}"),
]).partial(style=INTERVIEWER_STYLES["friendly"], resume_context="Not provided")


def create_interviewer_chain_with_memory(
    memory,
    model: str = "gemini-3.5-flash-lite",
    temperature: float = 0.7,
):
    """Create an interviewer chain with explicit conversation memory."""
    llm = ChatGoogleGenerativeAI(model=model, temperature=temperature)
    chain = (
        RunnablePassthrough.assign(
            history=lambda _: memory.chat_memory.messages
        )
        | interviewer_memory_prompt
        | llm
        | StrOutputParser()
    )
    return chain


session_store: dict[str, InMemoryChatMessageHistory] = {}


def get_session_history(session_id: str) -> BaseChatMessageHistory:
    """Get or create chat history for a session."""
    if session_id not in session_store:
        session_store[session_id] = InMemoryChatMessageHistory()
    return session_store[session_id]


def create_interviewer_with_history(
    model: str = "gemini-3.5-flash-lite",
    temperature: float = 0.7,
):
    """Create an interviewer chain with automatic RunnableWithMessageHistory."""
    llm = ChatGoogleGenerativeAI(model=model, temperature=temperature)
    chain = interviewer_memory_prompt | llm | StrOutputParser()

    return RunnableWithMessageHistory(
        chain,
        get_session_history,
        input_messages_key="input",
        history_messages_key="history",
    )
