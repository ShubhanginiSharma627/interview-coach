"""LangGraph-based adaptive interview workflow."""

import operator
from typing import Annotated, List, TypedDict

from langgraph.graph import END, StateGraph

from agents.tools import (
    get_easy_question,
    get_hard_question,
    get_medium_question,
)


class InterviewState(TypedDict):
    """State tracked across the LangGraph interview workflow."""

    messages: Annotated[List[str], operator.add]
    current_difficulty: str
    scores: List[int]
    current_topic_index: int
    topics: List[str]


def should_continue(state: InterviewState) -> str:
    """Decide whether to continue or end the interview."""
    if state["current_topic_index"] >= len(state["topics"]):
        return "end"
    return "continue"


def adjust_difficulty(state: InterviewState) -> dict:
    """Adjust difficulty based on recent performance."""
    scores = state["scores"]
    if len(scores) >= 2:
        recent_avg = sum(scores[-2:]) / 2
        if recent_avg > 7:
            return {"current_difficulty": "hard"}
        if recent_avg < 5:
            return {"current_difficulty": "easy"}
        return {"current_difficulty": "medium"}
    return {}


def ask_question(state: InterviewState) -> dict:
    """Generate and ask the next question based on current difficulty."""
    topic = state["topics"][state["current_topic_index"]]
    difficulty = state["current_difficulty"]

    tool_map = {
        "easy": get_easy_question,
        "medium": get_medium_question,
        "hard": get_hard_question,
    }
    question_tool = tool_map.get(difficulty, get_medium_question)
    question = question_tool.invoke({"topic": topic})

    return {
        "messages": [question],
        "current_topic_index": state["current_topic_index"] + 1,
    }


workflow = StateGraph(InterviewState)
workflow.add_node("adjust_difficulty", adjust_difficulty)
workflow.add_node("ask_question", ask_question)
workflow.add_conditional_edges(
    "ask_question",
    should_continue,
    {
        "continue": "adjust_difficulty",
        "end": END,
    },
)
workflow.add_edge("adjust_difficulty", "ask_question")
workflow.set_entry_point("adjust_difficulty")

app = workflow.compile()
