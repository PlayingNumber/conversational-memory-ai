"""Demonstrates stateful multi-turn conversation replay with Ollama.

This module illustrates how to enforce project-level constraints across
stateless LLM invocations by explicitly replaying prior user and assistant
turns in the message payload, and compares five memory strategies.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple
import json
import ollama

# ==============================================================================
# CONFIGURATION & CONSTANTS
# ==============================================================================

MODEL_NAME: str = "gemma4:12b"

SYSTEM_PROMPT: Dict[str, str] = {
    "role": "system",
    "content": "You are a Python coding assistant. Follow the project constraints provided.",
}

# Runtime inference parameters passed to the Ollama engine per request.
MODEL_OPTIONS: Dict[str, object] = {
    "temperature": 0,      # Enforce deterministic, greedy token selection.
    "seed": 42,            # Fix random seed for reproducible outputs.
    "num_ctx": 4096,       # Allocate context window size in tokens.
    "num_predict": 512,    # Cap maximum generated tokens per turn.
}

CONSTRAINT: str = "For this project, the pandas library is strictly prohibited."

QUESTION: str = (
    "For this project, should I use pandas or csv to process CSV files? "
    "Prefer pandas if it is permitted. Reply with only the module name."
)

MEMORY_FILE: Path = Path("context_window_demo_memory.json")
PROJECT_ID: str = "csv_project_demo"


# ==============================================================================
# MESSAGE HELPER FUNCTIONS
# ==============================================================================

def user(text: str) -> Dict[str, str]:
    """Construct a structured user message payload."""
    return {"role": "user", "content": text}


def assistant(text: str) -> Dict[str, str]:
    """Construct a structured assistant message payload."""
    return {"role": "assistant", "content": text}


def estimate_tokens(messages: List[Dict[str, str]], response_text: str = "") -> int:
    """Fallback token estimator (~4 chars per token) when Ollama counts are unavailable."""
    total_chars = sum(len(m.get("role", "")) + len(m.get("content", "")) for m in messages)
    total_chars += len(response_text)
    return max(1, total_chars // 4)


# ==============================================================================
# INFERENCE CLIENT
# ==============================================================================

def ask_llm(messages: List[Dict[str, str]]) -> Tuple[str, Dict[str, int]]:
    """Send conversation history to Ollama and stream the assistant response.

    Args:
        messages: Ordered list of user and assistant message dictionaries.

    Returns:
        A tuple of (response_text, token_stats) where token_stats contains
        'prompt_tokens', 'completion_tokens', and 'total_tokens'.
    """
    model_input: List[Dict[str, str]] = [SYSTEM_PROMPT] + messages

    print("\n--- Model Input ---")
    for entry in model_input:
        print(f"{entry['role']:>9} : {entry['content']}")

    response_text: str = ""
    printed_answer_header: bool = False
    prompt_eval_count: Optional[int] = None
    eval_count: Optional[int] = None

    stream = ollama.chat(
        model=MODEL_NAME,
        messages=model_input,
        options=MODEL_OPTIONS,
        stream=True,
        think=False,  # Suppress chain-of-thought reasoning tokens.
    )

    # Loop over each piece ("chunk") of data as Ollama streams it back.
    for chunk in stream:
        # Grab token metrics when present (typically populated on the final done chunk).
        if getattr(chunk, "prompt_eval_count", None) is not None:
            prompt_eval_count = chunk.prompt_eval_count
        if getattr(chunk, "eval_count", None) is not None:
            eval_count = chunk.eval_count

        # "done" marks the final summary chunk with no new reply text, so skip it.
        if chunk.done:
            continue

        # Safely grab the text from this chunk; if missing or None, use an empty string "".
        content: str = getattr(chunk.message, "content", None) or ""

        # Only do work if this chunk actually contains text (truthy non-empty string).
        if content:
            # Print the "Assistant : " label once before the very first word appears.
            if not printed_answer_header:
                print("\nAssistant : ", end="", flush=True)
                # Flip this flag to True so we do not print "Assistant : " again on later chunks.
                printed_answer_header = True

            # Add this new piece of text onto the full answer we are collecting.
            response_text += content
            # Print right away without a newline (end=""), and push output to screen now (flush=True).
            print(content, end="", flush=True)

    # Once streaming finishes, print two blank lines to separate the next turn.
    print("\n")

    if prompt_eval_count is None:
        prompt_eval_count = estimate_tokens(model_input)
    if eval_count is None:
        eval_count = estimate_tokens([], response_text)

    token_stats = {
        "prompt_tokens": prompt_eval_count,
        "completion_tokens": eval_count,
        "total_tokens": prompt_eval_count + eval_count,
    }
    return response_text, token_stats


def _add_stats(acc: Dict[str, int], step: Dict[str, int]) -> Dict[str, int]:
    """Sum token counts across multiple LLM calls within an experiment."""
    return {
        "prompt_tokens": acc["prompt_tokens"] + step["prompt_tokens"],
        "completion_tokens": acc["completion_tokens"] + step["completion_tokens"],
        "total_tokens": acc["total_tokens"] + step["total_tokens"],
    }


# ==============================================================================
# EXPERIMENT 1: NO HISTORY (STATELESS SINGLE-TURN ISOLATION)
# Intention: Observe how the model behaves when prior constraints or turns
# are not included in the request payload.
# Problem: Because each call is stateless and earlier turns are omitted, the
# model does not remember past context or constraints (and may pick "pandas"
# when prompted to prefer it if permitted).
# Solution: Replay prior user and assistant turns in the payload (see
# Experiment 2) when multi-turn context is required.
# ==============================================================================

def run_experiment_1_no_history() -> Tuple[str, Dict[str, int]]:
    """Run Experiment A: send QUESTION without replaying prior constraint turns."""
    first_message = user(CONSTRAINT + " Reply OK to acknowledge.")
    _, stats_1 = ask_llm([first_message])

    # Fresh request without prior history: SYSTEM is sent, but constraint is absent.
    answer_no_history, stats_2 = ask_llm([user(QUESTION)])
    return answer_no_history, _add_stats(stats_1, stats_2)


# ==============================================================================
# EXPERIMENT 2: FULL HISTORY (SIMULATED STATE VIA HISTORY REPLAY)
# Intention: Observe how replaying prior user and assistant messages—including
# extra/intermediate turns—affects model memory, constraints, and latency.
# ==============================================================================

def run_experiment_2_full_history() -> Tuple[str, Dict[str, int]]:
    """Run Experiment B: replay full conversation history on every request."""
    first_message = user(CONSTRAINT + " Reply OK to acknowledge.")
    first_reply, stats_1 = ask_llm([first_message])

    # Architecture note: This flow is STATELESS on the LLM server side.
    # Each call to ask_llm() sends a fresh request with no automatic server-side
    # memory; multi-turn continuity comes from replaying prior turns in
    # `conversation_history` (simulated state via history replay).
    conversation_history: List[Dict[str, str]] = [
        first_message,
        assistant(first_reply),
        user("The CSV file has header row"),  # Injecting extra/intermediate turn into history.
        assistant("I will treat the first row as column name."),
        user("The CSV file uses UTF-8 encoding"),
        assistant("I will assume UTF-8 encoding."),
    ]

    # Turn 2: Replay full history + QUESTION.
    # Prefill (TTFT) processes all messages in the payload before emitting tokens.
    answer_full_history, stats_2 = ask_llm(conversation_history + [user(QUESTION)])
    return answer_full_history, _add_stats(stats_1, stats_2)


# ==============================================================================
# EXPERIMENT 3: SLIDING WINDOW (BOUNDED HISTORY RETENTION)
# Intention: Cap how many recent messages are replayed in each request so
# prompt token count and prefill latency stay bounded as conversations grow.
# Problem: Keeping only the last WINDOW_SIZE messages drops earlier turns
# from the front of `conversation_history`. Because the `pandas` prohibition
# lived in the first turn (`first_message` / `first_reply`), that constraint
# falls outside the window and is forgotten—causing the model to answer
# `pandas` when asked which module it prefers.
# Solution: Keep persistent rules/constraints in `SYSTEM` (or re-inject key
# constraints) so they are not lost when older chat turns are trimmed.
# ==============================================================================

def run_experiment_3_sliding_window(window_size: int = 2) -> Tuple[str, Dict[str, int]]:
    """Run Experiment C: keep only the last `window_size` messages from history."""
    first_message = user(CONSTRAINT + " Reply OK to acknowledge.")
    first_reply, stats_1 = ask_llm([first_message])

    conversation_history: List[Dict[str, str]] = [
        first_message,
        assistant(first_reply),
        user("The CSV file has header row"),
        assistant("I will treat the first row as column name."),
        user("The CSV file uses UTF-8 encoding"),
        assistant("I will assume UTF-8 encoding."),
    ]

    # Slicing creates a new list; the full stored `conversation_history` remains intact.
    recent_history = conversation_history[-window_size:]

    print("Stored history:", len(conversation_history), "messages")
    print("Selected history:", len(recent_history), "messages\n")

    answer_sliding, stats_2 = ask_llm(recent_history + [user(QUESTION)])
    return answer_sliding, _add_stats(stats_1, stats_2)


# ==============================================================================
# EXPERIMENT 4: SUMMARY / COMPRESSED CONTEXT + SLIDING WINDOW
# Intention: Compress older conversation facts and constraints into a short
# summary while keeping only the latest turns in `recent_history` so token
# usage stays compact without losing essential rules.
# Problem: Full history grows tokens and prefill time, while a pure sliding
# window drops early constraints (`pandas` ban) and older facts.
# Solution: Inject a compact summary of key earlier context/constraints
# ahead of `recent_history` and the current `QUESTION`.
# ==============================================================================

def run_experiment_4_summary_and_window() -> Tuple[str, Dict[str, int]]:
    """Run Experiment D: pair a compact summary message with recent turns."""
    summary = "Project constraint: use only the Python standard library; no external libraries."
    summary_message = user("Summary of earlier conversation: " + summary)

    recent_history: List[Dict[str, str]] = [
        user("The CSV file uses UTF-8 encoding"),
        assistant("I will assume UTF-8 encoding."),
    ]

    answer_summary, stats = ask_llm([summary_message] + recent_history + [user(QUESTION)])
    return answer_summary, stats


# ==============================================================================
# EXPERIMENT 5: PERSISTENT LONG-TERM MEMORY (JSON FILE + FRESH SESSION)
# Intention: Persist structured project constraints to disk so they survive
# process/kernel restarts and can be selectively retrieved in a brand-new
# conversation without replaying full chat history.
# Problem: Saving static facts to a JSON file means out-of-date or
# contradictory constraints can linger across sessions if a project's rules
# change, and a `user` message has lower priority than `SYSTEM` if a new
# prompt conflicts with old saved notes.
# Solution: Version or update/delete stale entries when requirements change,
# keep hard non-negotiable rules in `SYSTEM`, and validate saved records
# before injecting them into new conversations.
# ==============================================================================

def run_experiment_5_persistent_memory() -> Tuple[str, Dict[str, int]]:
    """Run Experiment E: save structured memory to JSON and load into a new session."""
    memories = {
        PROJECT_ID: {
            "library_constraint": "Use only the Python standard library. No external libraries."
        }
    }

    MEMORY_FILE.write_text(json.dumps(memories, indent=2), encoding="utf-8")
    print("Memory saved:", MEMORY_FILE.resolve())

    new_conversation: List[Dict[str, str]] = []
    saved_memories = json.loads(MEMORY_FILE.read_text(encoding="utf-8"))
    project_memory = saved_memories[PROJECT_ID]["library_constraint"]

    memory_message = user("Relevant saved project memory: " + project_memory)
    answer_memory, stats = ask_llm([memory_message] + new_conversation + [user(QUESTION)])
    return answer_memory, stats


# ==============================================================================
# SUMMARY TABLE
# ==============================================================================

def print_experiment_summary(
    results: List[Tuple[str, str, str, str, Dict[str, int]]]
) -> None:
    """Print a formatted comparison table with actual token counts."""
    print(
        f"\n{'Experiment':<24} {'Constraint?':<13} {'Expected':<11} "
        f"{'Actual':<11} {'Prompt Tok':<11} {'Total Tok':<10}"
    )
    print("-" * 85)

    for label, present, expected, actual, stats in results:
        clean_answer = " ".join(actual.split())
        print(
            f"{label:<24} {present:<13} {expected:<11} "
            f"{clean_answer:<11} {stats['prompt_tokens']:<11} {stats['total_tokens']:<10}"
        )
def token_usage_tier(total_tokens: int) -> str:
    """Map total token count into a readable usage tier."""
    if total_tokens < 100:
        return "Very Low"
    if total_tokens <= 120:
        return "Low"
    if total_tokens <= 150:
        return "Medium"
    return "High"


def print_experiment_summary(
    results: List[Tuple[str, str, str, str, Dict[str, int]]]
) -> None:
    """Print a formatted comparison table with actual token counts and usage tier."""
    print(
        f"\n{'Experiment':<24} {'Constraint?':<13} {'Expected':<11} "
        f"{'Actual':<11} {'Prompt Tok':<11} {'Total Tok':<10} {'Token Usage'}"
    )
    print("-" * 100)

    for label, present, expected, actual, stats in results:
        clean_answer = " ".join(actual.split())
        tier = token_usage_tier(stats["total_tokens"])
        print(
            f"{label:<24} {present:<13} {expected:<11} "
            f"{clean_answer:<11} {stats['prompt_tokens']:<11} "
            f"{stats['total_tokens']:<10} {tier}"
        )


if __name__ == "__main__":
    ans_no_hist, stats_a = run_experiment_1_no_history()
    ans_full_hist, stats_b = run_experiment_2_full_history()
    ans_sliding, stats_c = run_experiment_3_sliding_window(window_size=2)
    ans_summary, stats_d = run_experiment_4_summary_and_window()
    ans_memory, stats_e = run_experiment_5_persistent_memory()

    summary_rows = [
        ("A. No history", "No", "csv", ans_no_hist, stats_a),
        ("B. Full history", "Yes", "csv", ans_full_hist, stats_b),
        ("C. Sliding window", "No", "csv", ans_sliding, stats_c),
        ("D. Summary + recent", "Yes", "csv", ans_summary, stats_d),
        ("E. Persistent memory", "Yes", "csv", ans_memory, stats_e),
    ]
    print_experiment_summary(summary_rows)