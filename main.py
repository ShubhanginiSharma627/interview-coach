"""Entry point for the AI Interview Coach application."""

import argparse

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from rich.console import Console
from rich.panel import Panel

from agents.coach import create_interview_agent
from interview_coach import InterviewCoach

from chains.evaluator import (
    create_evaluator_simple,
    create_report_generator,
    safe_evaluate,
)
from chains.interviewer import (
    INTERVIEW_TYPES,
    INTERVIEWER_STYLES,
    create_interviewer_chain,
    create_interviewer_chain_with_memory,
    create_interviewer_with_history,
    get_session_history,
)
from memory.conversation import create_memory
from rag.setup import setup_interview_rag


def run_basic_interview():
    """Run an interactive technical interview session in basic (stateless) mode."""
    load_dotenv()
    interviewer = create_interviewer_chain()

    config = {
        "interview_type": "technical Python",
        "level": "senior",
        "focus_area": f"Python fundamentals, OOP, and best practices. {INTERVIEW_TYPES['technical']}",
        "style": INTERVIEWER_STYLES["friendly"],
        "total_questions": 5,
    }

    print("=" * 50)
    print("AI Interview Coach - Basic Mode")
    print("=" * 50)
    print("Type 'quit' to exit\n")

    # Get first question
    response = interviewer.invoke({
        **config,
        "question_number": 1,
        "input": "Start the interview with your first question.",
    })
    print(f"\nInterviewer: {response}\n")

    question_num = 1
    while question_num < config["total_questions"]:
        try:
            answer = input("You: ")
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if answer.strip().lower() == "quit":
            break

        question_num += 1

        # Get next question (acknowledging previous answer)
        response = interviewer.invoke({
            **config,
            "question_number": question_num,
            "input": (
                f"The candidate answered: {answer}\n\n"
                f"Acknowledge briefly and ask question {question_num}."
            ),
        })
        print(f"\nInterviewer: {response}\n")

    print("\nInterview complete! Thank you for participating.")


def _print_history(messages):
    """Print formatted conversation history."""
    print("\n--- Conversation History ---")
    for msg in messages:
        role = "You" if isinstance(msg, HumanMessage) else "Interviewer"
        print(f"{role}: {msg.content[:100]}...")
    print("--- End History ---\n")


def run_interview_with_memory():
    """Run an interactive interview session using ConversationBufferMemory."""
    load_dotenv()
    memory = create_memory()
    interviewer = create_interviewer_chain_with_memory(memory)

    config = {
        "interview_type": "technical Python",
        "level": "senior",
        "focus_area": "Python fundamentals and design patterns",
        "style": INTERVIEWER_STYLES["friendly"],
    }

    print("=" * 50)
    print("AI Interview Coach - With Memory")
    print("=" * 50)
    print("Type 'quit' to exit, 'history' to see conversation\n")

    user_input = "Please start the interview."

    while True:
        response = interviewer.invoke({
            **config,
            "input": user_input,
        })

        memory.chat_memory.add_user_message(user_input)
        memory.chat_memory.add_ai_message(response)

        print(f"\nInterviewer: {response}\n")

        while True:
            try:
                user_input = input("You: ")
            except (EOFError, KeyboardInterrupt):
                print("\nInterview complete!")
                return memory

            if user_input.strip().lower() == "quit":
                print("\nInterview complete!")
                return memory
            if user_input.strip().lower() == "history":
                _print_history(memory.chat_memory.messages)
                continue
            break


def run_interview_with_history(session_id: str = "interview_001"):
    """Run an interactive interview session using RunnableWithMessageHistory."""
    load_dotenv()
    interviewer = create_interviewer_with_history()

    base_input = {
        "interview_type": "technical Python",
        "level": "senior",
        "focus_area": "Python fundamentals and design patterns",
        "style": INTERVIEWER_STYLES["friendly"],
    }
    invoke_config = {"configurable": {"session_id": session_id}}

    print("=" * 50)
    print("AI Interview Coach - With Session History")
    print("=" * 50)
    print("Type 'quit' to exit, 'history' to see conversation\n")

    user_input = "Please start the interview."

    while True:
        response = interviewer.invoke(
            {**base_input, "input": user_input},
            config=invoke_config,
        )
        print(f"\nInterviewer: {response}\n")

        while True:
            try:
                user_input = input("You: ")
            except (EOFError, KeyboardInterrupt):
                print("\nInterview complete!")
                return get_session_history(session_id)

            if user_input.strip().lower() == "quit":
                print("\nInterview complete!")
                return get_session_history(session_id)
            if user_input.strip().lower() == "history":
                _print_history(get_session_history(session_id).messages)
                continue
            break


def run_interview_with_feedback(
    session_id: str = "interview_001",
    total_questions: int = 5,
):
    """Run an interactive interview with real-time structured feedback and final report."""
    load_dotenv()
    interviewer = create_interviewer_with_history()
    evaluator = create_evaluator_simple()

    config = {"configurable": {"session_id": session_id}}
    interview_config = {
        "interview_type": "technical Python",
        "level": "senior",
        "focus_area": "Python internals",
        "style": INTERVIEWER_STYLES["friendly"],
    }

    scores = []
    transcript = []

    print("=" * 50)
    print("AI Interview Coach - Structured Feedback Mode")
    print("=" * 50)
    print("Type 'quit' to exit\n")

    current_question = interviewer.invoke(
        {**interview_config, "input": "Start the interview"},
        config=config,
    )
    print(f"\nInterviewer: {current_question}\n")

    for i in range(total_questions):
        try:
            answer = input("You: ")
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if answer.strip().lower() == "quit":
            break

        feedback = safe_evaluate(
            evaluator,
            question=current_question,
            answer=answer,
            level=interview_config["level"],
        )

        scores.append(feedback.score)
        transcript.append(f"Q: {current_question}\nA: {answer}")

        print(f"\n[Score: {feedback.score}/10 - {feedback.understanding}]")
        if feedback.improvements:
            print(f"[Tip: {feedback.improvements[0]}]")

        if i == total_questions - 1:
            break

        next_input = f"The candidate answered: {answer}"
        if feedback.follow_up_question:
            next_input += (
                f"\n\nConsider asking this follow-up: {feedback.follow_up_question}"
            )

        current_question = interviewer.invoke(
            {**interview_config, "input": next_input},
            config=config,
        )
        print(f"\nInterviewer: {current_question}\n")

    if not transcript:
        print("\nInterview ended before any answers were recorded.")
        return None

    print("\n" + "=" * 50)
    print("INTERVIEW REPORT")
    print("=" * 50)

    report_gen = create_report_generator()
    report = report_gen.invoke({
        "position": "Senior Python Developer",
        "level": interview_config["level"],
        "interview_type": "technical",
        "transcript": "\n\n".join(transcript),
        "scores": scores,
    })

    print(f"\nOverall Score: {report.overall_score}/10")
    print(f"Recommendation: {report.recommendation.upper()}")
    print(f"\nSummary: {report.summary}")
    print("\nStrengths:")
    for s in report.strengths:
        print(f"  ✓ {s}")
    print("\nAreas to Improve:")
    for a in report.areas_to_improve:
        print(f"  • {a}")
    print("\nSuggested Topics to Study:")
    for topic in report.suggested_topics_to_study:
        print(f"  - {topic}")

    return report


def run_rag_interview(
    job_description_path: str = "data/job_descriptions/senior_python.txt",
):
    """Run a RAG-powered interview generating job-specific questions."""
    load_dotenv()
    rag_components = setup_interview_rag(job_description_path)
    question_gen = rag_components["question_generator"]

    topics = [
        "async programming",
        "FastAPI",
        "message queues",
        "database design",
        "containerization",
    ]

    previous_questions = []

    print("=" * 50)
    print("RAG-Powered Interview Questions")
    print("=" * 50)
    print("Type 'quit' to exit\n")

    for i, topic in enumerate(topics, 1):
        question = question_gen.invoke({
            "topic": topic,
            "difficulty": "senior",
            "previous_questions": (
                ", ".join(previous_questions) if previous_questions else "None"
            ),
        })

        print(f"\nQ{i} ({topic}): {question}")
        previous_questions.append(question[:50] + "...")

        try:
            answer = input("\nYour answer: ")
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if answer.strip().lower() == "quit":
            break

        print("-" * 30)


def run_adaptive_interview():
    """Run an adaptive interview using the LangChain tool-calling agent."""
    load_dotenv()
    agent = create_interview_agent()

    interview_config = {
        "interview_type": "technical",
        "position": "Senior Python Developer",
        "topics": "Python, async programming, databases, API design",
    }

    print("=" * 50)
    print("Adaptive AI Interview Coach")
    print("=" * 50)
    print("The interviewer will adjust difficulty based on your performance.")
    print("Type 'quit' to exit\n")

    chat_history = []

    result = agent.invoke({
        **interview_config,
        "chat_history": chat_history,
        "input": "Start the interview. Ask the first question.",
    })

    print(f"\nInterviewer: {result['output']}\n")
    chat_history.append(("ai", result["output"]))

    while True:
        try:
            answer = input("You: ")
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if answer.strip().lower() == "quit":
            break

        chat_history.append(("human", answer))

        result = agent.invoke({
            **interview_config,
            "chat_history": chat_history,
            "input": (
                f"The candidate answered: {answer}\n\n"
                "Evaluate their answer and ask the next question, "
                "adjusting difficulty if needed."
            ),
        })

        print(f"\nInterviewer: {result['output']}\n")
        chat_history.append(("ai", result["output"]))

    print("\nInterview complete!")


def run_cli():
    """Run the complete AI Interview Coach CLI."""
    load_dotenv()
    console = Console()

    parser = argparse.ArgumentParser(description="AI Interview Coach")
    parser.add_argument("--job", "-j", help="Path to job description file")
    parser.add_argument("--resume", "-r", help="Path to candidate resume PDF/DOCX/TXT")
    parser.add_argument("--type", "-t", default="technical", help="Interview type")
    parser.add_argument("--level", "-l", default="senior", help="Position level")
    parser.add_argument(
        "--questions",
        "-q",
        type=int,
        default=5,
        help="Number of questions",
    )
    args = parser.parse_args()

    console.print(Panel.fit(
        "[bold cyan]AI Interview Coach[/bold cyan]\n"
        "Practice technical interviews with AI feedback",
        border_style="cyan",
    ))

    coach = InterviewCoach(
        job_description_path=args.job,
        resume_path=args.resume,
        interview_type=args.type,
        level=args.level,
        max_questions=args.questions,
    )

    session_id = "cli_session"
    topics = ["Python", "system design", "algorithms", "best practices", "behavioral"]
    selected_topics = topics[: args.questions]

    welcome = coach.start_interview(session_id, selected_topics)
    console.print(f"\n[bold green]Interviewer:[/bold green] {welcome}\n")

    while True:
        try:
            answer = console.input("[bold blue]You:[/bold blue] ")
        except (EOFError, KeyboardInterrupt):
            console.print("\n[yellow]Interview ended early.[/yellow]")
            break

        if answer.strip().lower() in ["quit", "exit", "q"]:
            console.print("[yellow]Interview ended early.[/yellow]")
            break

        result = coach.submit_answer(session_id, answer)
        feedback = result["feedback"]
        console.print(
            f"\n[dim]Score: {feedback.score}/10 - {feedback.understanding}[/dim]"
        )

        if result["is_complete"]:
            console.print("\n[bold]Generating your interview report...[/bold]\n")
            report = coach.generate_report(session_id)

            console.print(Panel(
                f"[bold]Overall Score: {report.overall_score}/10[/bold]\n"
                f"Recommendation: [cyan]{report.recommendation.upper()}[/cyan]\n\n"
                f"{report.summary}\n\n"
                "[green]Strengths:[/green]\n"
                + "\n".join(f"  • {s}" for s in report.strengths)
                + "\n\n"
                "[yellow]Areas to Improve:[/yellow]\n"
                + "\n".join(f"  • {a}" for a in report.areas_to_improve),
                title="Interview Report",
                border_style="green",
            ))
            break

        console.print(
            f"\n[bold green]Interviewer:[/bold green] {result['next_question']}\n"
        )
        console.print(
            f"[dim]({result['questions_remaining']} questions remaining)[/dim]\n"
        )


if __name__ == "__main__":
    run_cli()
