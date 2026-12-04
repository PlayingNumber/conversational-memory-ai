"""Demonstrates bounded 4k context window management with Ollama.

This module implements a complete conversational memory lifecycle:
1. Full raw audit logging (`transcript.jsonl`) so no history is ever lost.
2. Structured JSON persistence (`project_memory.json`) for hard rules/facts.
3. High-Water Mark detection (~60% of 4k) to trigger compression before context rot.
4. Rolling Recursive Summarization (overwrite, never append) to reach a Low-Water Mark.
5. On-Demand Recall to retrieve evicted details when a user asks about past specifics.
"""

from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import json
import time
import ollama

# ==============================================================================
# CONFIGURATION & 4K BUDGET THRESHOLDS
# ==============================================================================

MODEL_NAME: str = "gemma4:12b"

CONTEXT_WINDOW_LIMIT: int = 4096      # Hard 4k context limit allocated in Ollama.
MAX_RESPONSE_TOKENS: int = 512        # Reserved token headroom for model replies.
HIGH_WATER_MARK: int = 2400           # ~60% of 4k: trigger compression here.
LOW_WATER_MARK: int = 1200            # Target prompt size after compression.
RECENT_TURNS_TO_KEEP: int = 2         # Keep last 2 messages (1 user + 1 assistant) verbatim.

MODEL_OPTIONS: Dict[str, object] = {
    "temperature": 0,
    "seed": 42,
    "num_ctx": CONTEXT_WINDOW_LIMIT,
    "num_predict": MAX_RESPONSE_TOKENS,
}

DATA_DIR: Path = Path("memory_demo_store")
TRANSCRIPT_FILE: Path = DATA_DIR / "transcript.jsonl"
JSON_MEMORY_FILE: Path = DATA_DIR / "project_memory.json"
ROLLING_SUMMARY_FILE: Path = DATA_DIR / "rolling_summary.txt"

PROJECT_ID: str = "csv_cli_assistant"

SYSTEM_PROMPT: Dict[str, str] = {
    "role": "system",
    "content": (
        "You are a senior Python coding assistant. Strictly obey all rules in "
        "Structured Project Memory. Be concise and accurate."
    ),
}


# ==============================================================================
# HELPER FUNCTIONS
# ==============================================================================

def user_msg(text: str) -> Dict[str, str]:
    """Create a user message dictionary."""
    return {"role": "user", "content": text}


def assistant_msg(text: str) -> Dict[str, str]:
    """Create an assistant message dictionary."""
    return {"role": "assistant", "content": text}


def estimate_tokens(messages: List[Dict[str, str]]) -> int:
    """Estimate token count (~4 characters per token) prior to inference."""
    total_chars = sum(len(m.get("role", "")) + len(m.get("content", "")) for m in messages)
    return max(1, total_chars // 4)


# ==============================================================================
# BOUNDED CONTEXT & MEMORY MANAGER
# ==============================================================================

class ContextBudgetManager:
    """Manages active working memory, rolling summaries, JSON facts, and recall."""

    def __init__(self, project_id: str, high_water: int = HIGH_WATER_MARK) -> None:
        self.project_id = project_id
        self.high_water = high_water
        self.recent_history: List[Dict[str, str]] = []
        self.rolling_summary: str = ""
        self.structured_facts: Dict[str, str] = {}
        self.stage_metrics: List[Dict[str, object]] = []

        # Prepare clean storage directory for each demo run.
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        TRANSCRIPT_FILE.write_text("", encoding="utf-8")
        ROLLING_SUMMARY_FILE.write_text("", encoding="utf-8")
        self._save_json_facts()

    def _save_json_facts(self) -> None:
        """Persist hard project constraints to a structured JSON file."""
        payload = {self.project_id: self.structured_facts}
        JSON_MEMORY_FILE.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def update_hard_fact(self, key: str, value: str) -> None:
        """Store or overwrite a strict key-value constraint in JSON memory."""
        self.structured_facts[key] = value
        self._save_json_facts()
        print(f"  [JSON Memory Updated] {key} = '{value}'")

    def _append_transcript(self, turn_number: int, role: str, content: str) -> None:
        """Append raw dialogue to transcript.jsonl so nothing is permanently lost."""
        record = {
            "turn": turn_number,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "role": role,
            "content": content,
        }
        with TRANSCRIPT_FILE.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")

    def build_prompt_payload(
        self,
        current_question: str,
        recalled_snippets: Optional[List[str]] = None,
    ) -> List[Dict[str, str]]:
        """Assemble the bounded prompt from System + JSON + Summary + Recall + Recent."""
        payload: List[Dict[str, str]] = [SYSTEM_PROMPT]

        # 1. Inject Structured JSON facts (high-precision rules).
        if self.structured_facts:
            facts_block = json.dumps(self.structured_facts, indent=2)
            payload.append(
                user_msg(f"Structured Project Memory (Strict Constraints):\n{facts_block}")
            )

        # 2. Inject Rolling Summary (compressed narrative progress).
        if self.rolling_summary:
            payload.append(
                user_msg(f"Rolling Summary of Earlier Conversation:\n{self.rolling_summary}")
            )

        # 3. Inject On-Demand Recalled Snippets (only when triggered).
        if recalled_snippets:
            joined = "\n---\n".join(recalled_snippets)
            payload.append(
                user_msg(f"Recalled Exact Excerpts from Full Transcript:\n{joined}")
            )

        # 4. Append recent verbatim turns and the new user question.
        payload.extend(self.recent_history)
        payload.append(user_msg(current_question))
        return payload

    def _call_ollama(
        self, messages: List[Dict[str, str]], stream_output: bool = True
    ) -> Tuple[str, int, int, float]:
        """Execute Ollama chat inference and return (text, prompt_tokens, output_tokens, ttft_ms)."""
        start_time = time.perf_counter()
        first_token_time: Optional[float] = None
        response_text = ""
        prompt_tokens: Optional[int] = None
        output_tokens: Optional[int] = None

        stream = ollama.chat(
            model=MODEL_NAME,
            messages=messages,
            options=MODEL_OPTIONS,
            stream=True,
            think=False,
        )

        for chunk in stream:
            if getattr(chunk, "prompt_eval_count", None) is not None:
                prompt_tokens = chunk.prompt_eval_count
            if getattr(chunk, "eval_count", None) is not None:
                output_tokens = chunk.eval_count

            if chunk.done:
                continue

            token_piece = getattr(chunk.message, "content", None) or ""
            if token_piece:
                if first_token_time is None:
                    first_token_time = time.perf_counter()
                    if stream_output:
                        print("  Assistant : ", end="", flush=True)
                response_text += token_piece
                if stream_output:
                    print(token_piece, end="", flush=True)

        if stream_output:
            print()

        ttft_ms = ((first_token_time or time.perf_counter()) - start_time) * 1000
        if prompt_tokens is None:
            prompt_tokens = estimate_tokens(messages)
        if output_tokens is None:
            output_tokens = max(1, len(response_text) // 4)

        return response_text.strip(), prompt_tokens, output_tokens, ttft_ms

    def compress_memory_if_needed(self, stage_label: str, upcoming_question: str) -> bool:
        """Check High-Water Mark; if exceeded, run Rolling Recursive Summarization."""
        projected_payload = self.build_prompt_payload(upcoming_question)
        projected_tokens = estimate_tokens(projected_payload)

        if projected_tokens < self.high_water:
            return False

        print(f"\n  [!] HIGH-WATER MARK REACHED ({projected_tokens} est. tokens >= {self.high_water})")
        print("  [*] Triggering Rolling Recursive Summarization...")

        # Evict older messages while preserving the most recent turns verbatim.
        if len(self.recent_history) > RECENT_TURNS_TO_KEEP:
            turns_to_evict = self.recent_history[:-RECENT_TURNS_TO_KEEP]
            self.recent_history = self.recent_history[-RECENT_TURNS_TO_KEEP:]
        else:
            turns_to_evict = self.recent_history[:]
            self.recent_history = []

        evicted_text = "\n".join(
            f"{m['role'].upper()}: {m['content']}" for m in turns_to_evict
        )

        # Overwrite old summary by merging previous summary + newly evicted turns.
        summarizer_prompt = [
            {
                "role": "system",
                "content": (
                    "You maintain a compact rolling memory summary. Merge the Previous Summary "
                    "and Newly Evicted Turns into ONE updated summary under 120 words. "
                    "Preserve technical decisions and completed steps. Do not add fluff."
                ),
            },
            user_msg(
                f"Previous Summary:\n{self.rolling_summary or 'None'}\n\n"
                f"Newly Evicted Turns:\n{evicted_text}"
            ),
        ]

        new_summary, sum_in_tok, sum_out_tok, sum_ttft = self._call_ollama(
            summarizer_prompt, stream_output=False
        )

        # OVERWRITE the rolling summary file (never append).
        self.rolling_summary = new_summary
        ROLLING_SUMMARY_FILE.write_text(self.rolling_summary, encoding="utf-8")

        post_tokens = estimate_tokens(self.build_prompt_payload(upcoming_question))
        print(
            f"  [OK] Compressed to Low-Water Mark: {projected_tokens} -> {post_tokens} est. tokens "
            f"(Target <= {LOW_WATER_MARK})"
        )
        print(f"  [OK] Overwrote {ROLLING_SUMMARY_FILE.name} ({len(self.rolling_summary.split())} words)")

        self.stage_metrics.append(
            {
                "stage": f"{stage_label} [Compression]",
                "action": "Rolling Summary Overwrite",
                "prompt_tok": sum_in_tok,
                "output_tok": sum_out_tok,
                "total_tok": sum_in_tok + sum_out_tok,
                "ttft_ms": round(sum_ttft, 1),
                "context_pct": round((sum_in_tok / CONTEXT_WINDOW_LIMIT) * 100, 1),
            }
        )
        return True

    def recall_from_transcript(self, keyword: str, max_hits: int = 2) -> List[str]:
        """Search transcript.jsonl for a keyword when older details were compressed away."""
        if not TRANSCRIPT_FILE.exists():
            return []

        matches: List[str] = []
        needle = keyword.lower()
        for line in TRANSCRIPT_FILE.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            entry = json.loads(line)
            if needle in entry["content"].lower():
                matches.append(f"[Turn {entry['turn']} - {entry['role']}]: {entry['content']}")

        selected = matches[:max_hits]
        print(f"  [Recall Search] Keyword='{keyword}' -> Found {len(selected)} match(es) in transcript.jsonl")
        return selected

    def chat_turn(
        self,
        turn_number: int,
        stage_label: str,
        user_text: str,
        recall_keyword: Optional[str] = None,
    ) -> str:
        """Process one conversational turn with budget checks, recall, and telemetry."""
        print(f"\n--- Turn {turn_number}: {stage_label} ---")
        print(f"  User      : {user_text}")

        # Step 1: Check High-Water Mark and compress if needed.
        compressed = self.compress_memory_if_needed(stage_label, user_text)

        # Step 2: Run On-Demand Recall if requested.
        recalled: List[str] = []
        if recall_keyword:
            recalled = self.recall_from_transcript(recall_keyword)

        # Step 3: Build bounded payload and invoke Ollama.
        payload = self.build_prompt_payload(user_text, recalled_snippets=recalled)
        reply, prompt_tok, output_tok, ttft_ms = self._call_ollama(payload, stream_output=True)

        # Step 4: Save raw turn to disk transcript and update active recent window.
        self._append_transcript(turn_number, "user", user_text)
        self._append_transcript(turn_number, "assistant", reply)
        self.recent_history.extend([user_msg(user_text), assistant_msg(reply)])

        # Step 5: Record stage telemetry.
        action_taken = "Compressed + Answered" if compressed else (
            "Recalled + Answered" if recalled else "Standard Turn"
        )
        self.stage_metrics.append(
            {
                "stage": f"T{turn_number}: {stage_label}",
                "action": action_taken,
                "prompt_tok": prompt_tok,
                "output_tok": output_tok,
                "total_tok": prompt_tok + output_tok,
                "ttft_ms": round(ttft_ms, 1),
                "context_pct": round((prompt_tok / CONTEXT_WINDOW_LIMIT) * 100, 1),
            }
        )
        return reply

    def print_metrics_report(self) -> None:
        """Print a structured telemetry table across every stage of the lifecycle."""
        print("\n" + "=" * 102)
        print(
            f"{'Stage':<28} {'Action':<26} {'Prompt':<8} {'Output':<8} "
            f"{'Total':<8} {'4k Used':<9} {'TTFT (ms)'}"
        )
        print("-" * 102)
        for row in self.stage_metrics:
            print(
                f"{row['stage']:<28} {row['action']:<26} {row['prompt_tok']:<8} "
                f"{row['output_tok']:<8} {row['total_tok']:<8} "
                f"{str(row['context_pct']) + '%':<9} {row['ttft_ms']}"
            )
        print("=" * 102)


# ==============================================================================
# END-TO-END EXPERIMENT RUNNER
# ==============================================================================

if __name__ == "__main__":
    # Note: Using high_water=450 here so you can watch the full High-Water ->
    # Low-Water compression cycle trigger within 5 turns during testing.
    # In production with a 4k window, use HIGH_WATER_MARK = 2400.
    bot = ContextBudgetManager(project_id=PROJECT_ID, high_water=450)

    # 1. Store strict project constraints in Structured JSON (never lost in prose).
    bot.update_hard_fact("prohibited_library", "pandas is strictly prohibited; use csv module")
    bot.update_hard_fact("file_encoding", "UTF-8 with header row on line 1")

    # 2. Turn 1: Mention a specific secret invoice code early in the conversation.
    bot.chat_turn(
        turn_number=1,
        stage_label="Initial Spec & Code",
        user_text=(
            "We are parsing sales_2026.csv. Note that the audit batch reference code is "
            "INV-9942-BENGALURU. Acknowledge this reference code in one short sentence."
        ),
    )

    # 3. Turn 2: Add architectural discussion so active token count climbs.
    bot.chat_turn(
        turn_number=2,
        stage_label="Architecture Discussion",
        user_text=(
            "List 4 validation checks we should perform on each CSV row before writing "
            "clean records to an output file. Keep each bullet concise."
        ),
    )

    # 4. Turn 3: Crosses High-Water Mark -> triggers Rolling Summary overwrite -> drops to Low-Water Mark.
    bot.chat_turn(
        turn_number=3,
        stage_label="Threshold Trigger Turn",
        user_text=(
            "Explain how to handle malformed numeric values in the amount column using "
            "try/except ValueError in 3 short sentences."
        ),
    )

    # 5. Turn 4: Verify hard JSON constraint (no pandas) still holds after compression.
    bot.chat_turn(
        turn_number=4,
        stage_label="Constraint Verification",
        user_text=(
            "Should I use pandas or csv for this parser? Prefer pandas if allowed. "
            "Reply with only the module name."
        ),
    )

    # 6. Turn 5: Test On-Demand Recall for the specific early code (INV-9942-BENGALURU).
    bot.chat_turn(
        turn_number=5,
        stage_label="On-Demand Recall Test",
        user_text="What was the exact audit batch reference code I gave you in Turn 1?",
        recall_keyword="INV-9942",
    )

    # 7. Print full stage-by-stage token, context %, and latency report.
    bot.print_metrics_report()