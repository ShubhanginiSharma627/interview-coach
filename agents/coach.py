"""Adaptive interview agent using LangChain tools and Gemini."""

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_google_genai import ChatGoogleGenerativeAI

try:
    from langchain_classic.agents import AgentExecutor, create_tool_calling_agent
except ImportError:  # pragma: no cover - LangChain < 1.0 fallback
    from langchain.agents import AgentExecutor, create_tool_calling_agent

from agents.tools import (
    evaluate_answer,
    get_easy_question,
    get_hard_question,
    get_interview_status,
    get_medium_question,
    set_difficulty,
)


def create_interview_agent(
    model: str = "gemini-3.5-flash-lite",
    temperature: float = 0.5,
    verbose: bool = True,
):
    """Create an adaptive interview agent."""
    tools = [
        get_easy_question,
        get_medium_question,
        get_hard_question,
        evaluate_answer,
        get_interview_status,
        set_difficulty,
    ]

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """You are an adaptive technical interview coach.

Your job is to conduct a fair but thorough interview that adjusts to the candidate's level.

Strategy:
1. Start with medium difficulty
2. If avg_score > 7 for 2+ questions, increase difficulty
3. If avg_score < 5 for 2+ questions, decrease difficulty
4. Always evaluate answers before asking next question
5. Cover different topics throughout the interview

Be encouraging but honest. After each answer, briefly acknowledge it before moving on.

Current interview context:
- Interview type: {interview_type}
- Position: {position}
- Topics to cover: {topics}
""",
        ),
        MessagesPlaceholder(variable_name="chat_history", optional=True),
        ("human", "{input}"),
        MessagesPlaceholder(variable_name="agent_scratchpad"),
    ])

    llm = ChatGoogleGenerativeAI(model=model, temperature=temperature)
    agent = create_tool_calling_agent(llm, tools, prompt)

    return AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=verbose,
        max_iterations=5,
        handle_parsing_errors=True,
    )
