"""
Challenge 01: Multi-Step Chain with LCEL
=========================================
Build a multi-step LCEL chain that:
  1. Takes a topic as input
  2. Generates three interview questions about that topic
  3. Passes both the topic and generated questions to a second step
  4. Answers each question with a concise explanation

Key LCEL concepts demonstrated:
  - Pipe operator (|) for chain composition
  - RunnablePassthrough.assign() to preserve input while adding computed keys
  - RunnableLambda for custom transformations
  - StrOutputParser for text extraction
  - How to pass structured data between steps

Note: This file uses a mock LLM so it runs without API credentials.
To use a real LLM, replace MockLLM with:
  from langchain_openai import ChatOpenAI
  llm = ChatOpenAI(model="gpt-4o-mini")
"""

from typing import Any
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.callbacks.manager import CallbackManagerForLLMRun


# ---------------------------------------------------------------------------
# Mock LLM — deterministic responses for standalone execution
# ---------------------------------------------------------------------------

class MockLLM(BaseChatModel):
    """A deterministic mock LLM for testing without API credentials."""

    model_name: str = "mock-model"

    @property
    def _llm_type(self) -> str:
        return "mock"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        last_content = messages[-1].content if messages else ""

        # Route to different mock responses based on the prompt content
        if "generate" in last_content.lower() and "question" in last_content.lower():
            response_text = self._mock_questions(last_content)
        elif "answer" in last_content.lower():
            response_text = self._mock_answers(last_content)
        else:
            response_text = "This is a generic mock response."

        message = AIMessage(content=response_text)
        return ChatResult(generations=[ChatGeneration(message=message)])

    def _mock_questions(self, prompt: str) -> str:
        # Extract the topic from the prompt (simplified)
        topic = "this topic"
        for line in prompt.split("\n"):
            if "topic:" in line.lower():
                topic = line.split(":", 1)[-1].strip()
                break
        return (
            f"Q1: What are the core principles of {topic}?\n"
            f"Q2: How does {topic} compare to alternative approaches?\n"
            f"Q3: What are the most common pitfalls when working with {topic}?"
        )

    def _mock_answers(self, prompt: str) -> str:
        return (
            "A1: The core principles involve encapsulation, clear interfaces, "
            "and separation of concerns. Each principle reduces cognitive load "
            "and improves maintainability.\n\n"
            "A2: Compared to alternatives, this approach trades some initial "
            "complexity for long-term flexibility and testability. The trade-off "
            "is often worthwhile in production systems.\n\n"
            "A3: Common pitfalls include premature optimisation, ignoring edge "
            "cases in error handling, and insufficient logging for observability."
        )


# ---------------------------------------------------------------------------
# Chain construction
# ---------------------------------------------------------------------------

def build_question_chain(llm: BaseChatModel) -> Any:
    """
    Step 1: Generate questions about the topic.
    Input:  {"topic": str}
    Output: str (newline-separated questions)
    """
    question_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are an expert technical interviewer. Generate exactly three "
            "insightful interview questions. Number them Q1, Q2, Q3.",
        ),
        (
            "human",
            "Topic: {topic}\n\nGenerate three interview questions about this topic.",
        ),
    ])
    return question_prompt | llm | StrOutputParser()


def build_answer_chain(llm: BaseChatModel) -> Any:
    """
    Step 2: Answer the generated questions.
    Input:  {"topic": str, "questions": str}
    Output: str (detailed answers)
    """
    answer_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a senior software engineer. Provide concise but thorough "
            "answers to interview questions. Label your answers A1, A2, A3.",
        ),
        (
            "human",
            "Topic: {topic}\n\nQuestions:\n{questions}\n\nAnswer each question.",
        ),
    ])
    return answer_prompt | llm | StrOutputParser()


def build_full_chain(llm: BaseChatModel) -> Any:
    """
    Compose the full two-step pipeline.

    Data flow:
      {"topic": "X"}
        -> question_chain generates questions
        -> RunnablePassthrough.assign adds "questions" key to dict
        -> {"topic": "X", "questions": "Q1: ...\nQ2: ...\nQ3: ..."}
        -> answer_chain produces final answers

    The key insight: RunnablePassthrough.assign(key=runnable) runs the
    runnable on the CURRENT input dict and adds the result as a new key,
    without losing the original keys.
    """
    question_chain = build_question_chain(llm)
    answer_chain = build_answer_chain(llm)

    full_chain = (
        RunnablePassthrough.assign(questions=question_chain)
        | answer_chain
    )
    return full_chain


def build_chain_with_intermediate_output(llm: BaseChatModel) -> Any:
    """
    Extended version that returns both questions and answers.

    Uses RunnablePassthrough.assign twice to accumulate output at each step.

    Input:  {"topic": str}
    Output: {"topic": str, "questions": str, "answers": str}
    """
    question_chain = build_question_chain(llm)
    answer_chain = build_answer_chain(llm)

    # Step 1: add questions to the dict
    # Step 2: add answers to the dict (now has both topic and questions)
    full_chain = (
        RunnablePassthrough.assign(questions=question_chain)
        | RunnablePassthrough.assign(answers=answer_chain)
    )
    return full_chain


def format_output(result: dict) -> str:
    """Format the structured output for display."""
    lines = [
        "=" * 60,
        f"TOPIC: {result['topic']}",
        "=" * 60,
        "",
        "GENERATED QUESTIONS:",
        "-" * 40,
        result["questions"],
        "",
        "ANSWERS:",
        "-" * 40,
        result["answers"],
        "=" * 60,
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Demonstrate streaming
# ---------------------------------------------------------------------------

def demonstrate_streaming(llm: BaseChatModel, topic: str) -> None:
    """Show how the same chain streams output token by token."""
    print("\n[Streaming demo — answers only]")
    print("-" * 40)

    # For streaming demo, use just the answer chain with pre-defined questions
    answer_chain = build_answer_chain(llm)

    mock_questions = (
        "Q1: What is the Runnable interface?\n"
        "Q2: How does RunnablePassthrough work?\n"
        "Q3: When would you use RunnableParallel?"
    )

    for chunk in answer_chain.stream({"topic": topic, "questions": mock_questions}):
        print(chunk, end="", flush=True)
    print("\n" + "-" * 40)


# ---------------------------------------------------------------------------
# Demonstrate batch processing
# ---------------------------------------------------------------------------

def demonstrate_batch(llm: BaseChatModel, topics: list[str]) -> list[dict]:
    """Show batch processing of multiple topics in parallel."""
    chain = build_chain_with_intermediate_output(llm)
    inputs = [{"topic": t} for t in topics]
    results = chain.batch(inputs, config={"max_concurrency": 3})
    return results


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("Challenge 01: Multi-Step LCEL Chain")
    print("=" * 60)

    llm = MockLLM()

    # --- Example 1: Basic two-step chain (questions -> answers) ---
    print("\n[Example 1: Basic chain — final output only]")
    basic_chain = build_full_chain(llm)
    answer = basic_chain.invoke({"topic": "LangChain Expression Language (LCEL)"})
    print(answer)

    # --- Example 2: Chain that preserves intermediate outputs ---
    print("\n[Example 2: Chain with intermediate outputs]")
    full_chain = build_chain_with_intermediate_output(llm)
    result = full_chain.invoke({"topic": "LangChain Expression Language (LCEL)"})

    print(format_output(result))

    # --- Example 3: Streaming ---
    demonstrate_streaming(llm, "LCEL")

    # --- Example 4: Batch processing ---
    print("\n[Example 4: Batch processing — 3 topics in parallel]")
    topics = ["Python asyncio", "Vector databases", "Transformer architecture"]
    batch_results = demonstrate_batch(llm, topics)
    for r in batch_results:
        print(f"\nTopic: {r['topic']}")
        print(f"First question: {r['questions'].split(chr(10))[0]}")

    # --- Example 5: Inspect the chain schema ---
    print("\n[Example 5: Chain schema introspection]")
    chain = build_chain_with_intermediate_output(llm)
    print("Input schema:", chain.input_schema.model_json_schema())
