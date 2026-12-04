"""All-in-one 4k Context Window & Conversational Memory Lab with Ollama.

Designed for beginners learning how stateless LLM context builds up over
turns and how to keep a 4,096-token (4k) context window healthy without
losing rules or historical details.

What this single script demonstrates and verifies:
1. Context Stack Growth: How replaying messages increases prompt tokens and
   context percentage over time.
2. High-Water Mark Trigger: Detecting when projected prompt tokens cross a
   safe threshold (e.g., ~60% of 4k = 2,400 tokens; set to 200 below for
   fast testing) before context rot or truncation happens.
3. Rolling Recursive Summarization (Overwrite, Never Append): Evicting older
   turns, merging them with the previous summary into ONE concise summary, and
   overwriting `rolling_summary.txt` to bring context down toward a Low-Water
   Mark (~1,200 tokens in production).
4. Structured JSON Memory (`project_memory.json`): Storing strict rules as
   key-value pairs so prose summarization never drops or rewrites them.
5. Full Raw Transcript (`transcript.jsonl`) + On-Demand Recall: Saving every
   turn to disk and searching it only when a specific evicted detail is asked.
6. Stage-by-Stage Narrative + Metrics Report: Explains what we did, which
   logic ran, and what happened at every step, plus exact token/TTFT numbers.
"""

from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import json
import time
import ollama

# ==============================================================================
# 1. CONFIGURATION & 4K CONTEXT BUDGET SETTINGS
# ==============================================================================

MODEL_NAME: str = "gemma4:12b"

CONTEXT_WINDOW_LIMIT: int = 4096       # 4k context window size in Ollama.
MAX_RESPONSE_TOKENS: int = 512         # Reserve space for model output tokens.
PRODUCTION_HIGH_WATER: int = 2400      # ~60% of 4k: recommended production trigger.
PRODUCTION_LOW_WATER: int = 1200       # Target prompt token size after compression.
RECENT_TURNS_TO_KEEP: int = 2          # Keep last 2 messages (1 user + 1 assistant) verbatim.

MODEL_OPTIONS: Dict[str, object] = {
    "temperature": 0,                  # Deterministic output for repeatable experiments.
    "seed": 42,
    "num_ctx": CONTEXT_WINDOW_LIMIT,
    "num_predict": MAX_RESPONSE_TOKENS,
}

STORE_DIR: Path = Path("memory_lab_store")
TRANSCRIPT_FILE: Path = STORE_DIR / "transcript.jsonl"
JSON_MEMORY_FILE: Path = STORE_DIR / "project_memory.json"
ROLLING_SUMMARY_FILE: Path = STORE_DIR / "rolling_summary.txt"

PROJECT_ID: str = "csv_cli_assistant"

SYSTEM_PROMPT: Dict[str, str] = {
    "role": "system",
    "content": (
        "You are a concise, accurate Python coding assistant. "
        "Always honor Structured Project Memory constraints."
    ),
}


# ==============================================================================
# 2. MESSAGE HELPERS
# ==============================================================================

def user_msg(text: str) -> Dict[str, str]:
    """Build a user chat message dictionary."""
    return {"role": "user", "content": text}


def assistant_msg(text: str) -> Dict[str, str]:
    """Build an assistant chat message dictionary."""
    return {"role": "assistant", "content": text}


# ==============================================================================
# 3. MEMORY & CONTEXT BUDGET MANAGER
# ==============================================================================

class MemoryLifecycleLab:
    """Manages and explains every phase of 4k context window memory."""

    def __init__(self, project_id: str, high_water_tokens: int = 200) -> None:
        self.project_id = project_id
        self.high_water_tokens = high_water_tokens
        self.recent_history: List[Dict[str, str]] = []
        self.rolling_summary: str = ""
        self.structured_facts: Dict[str, str] = {}
        self.stage_metrics: List[Dict[str, object]] = []
        self.stage_explanations: List[Dict[str, str]] = []

        # Starts at 4.0 chars/token, then calibrates using real Ollama token counts.
        self.chars_per_token: float = 4.0

        # Reset demo files cleanly for each experiment run.
        STORE_DIR.mkdir(parents=True, exist_ok=True)
        TRANSCRIPT_FILE.write_text("", encoding="utf-8")
        ROLLING_SUMMARY_FILE.write_text("", encoding="utf-8")
        self._persist_json_facts()

    @staticmethod
    def _payload_chars(messages: List[Dict[str, str]]) -> int:
        """Count total characters across roles and message contents."""
        return sum(len(m.get("role", "")) + len(m.get("content", "")) for m in messages)

    def estimate_tokens(self, messages: List[Dict[str, str]]) -> int:
        """Estimate tokens before calling Ollama using calibrated chars-per-token."""
        total_chars = self._payload_chars(messages)
        return max(1, int(total_chars / self.chars_per_token))

    def _persist_json_facts(self) -> None:
        """Write structured project facts/rules to JSON on disk."""
        data = {self.project_id: self.structured_facts}
        JSON_MEMORY_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def set_hard_fact(self, key: str, value: str) -> None:
        """Store or overwrite a strict rule/fact in Structured JSON memory."""
        self.structured_facts[key] = value
        self._persist_json_facts()
        print(f"  [JSON Fact Saved] {key} -> {value}")

    def _log_raw_transcript(self, turn_num: int, role: str, content: str) -> None:
        """Append every raw message to transcript.jsonl (never deleted)."""
        record = {
            "turn": turn_num,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "role": role,
            "content": content,
        }
        with TRANSCRIPT_FILE.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    def print_context_stack(self, title: str, upcoming_question: str = "") -> int:
        """Print a beginner-friendly visual of how context layers stack up."""
        payload = self.build_prompt(upcoming_question, recalled_snippets=None)
        est_tok = self.estimate_tokens(payload)
        pct = (est_tok / CONTEXT_WINDOW_LIMIT) * 100

        print(f"\n  +--- CONTEXT STACK SNAPSHOT: {title} ---")
        print(f"  | 1. System Prompt      : 1 message")
        print(f"  | 2. Structured JSON    : {len(self.structured_facts)} rule(s) -> {list(self.structured_facts.keys())}")
        print(f"  | 3. Rolling Summary    : {'Yes (' + str(len(self.rolling_summary.split())) + ' words)' if self.rolling_summary else 'Empty'}")
        print(f"  | 4. Recent History     : {len(self.recent_history)} verbatim message(s) (max kept={RECENT_TURNS_TO_KEEP})")
        print(
            f"  | Est. Prompt Budget    : ~{est_tok} / {CONTEXT_WINDOW_LIMIT} tokens "
            f"({pct:.1f}% of 4k) | Ratio={self.chars_per_token:.2f} c/t | High-Water={self.high_water_tokens}"
        )
        print(f"  +----------------------------------------------------------")
        return est_tok

    def _record_explanation(
        self,
        stage: str,
        what_we_did: str,
        logic_used: str,
        what_happened: str,
    ) -> None:
        """Store a human-readable explanation of what happened at this stage."""
        self.stage_explanations.append(
            {
                "stage": stage,
                "what_we_did": what_we_did,
                "logic_used": logic_used,
                "what_happened": what_happened,
            }
        )

    def build_prompt(
        self,
        question: str,
        recalled_snippets: Optional[List[str]] = None,
    ) -> List[Dict[str, str]]:
        """Assemble prompt layers in priority order."""
        messages: List[Dict[str, str]] = [SYSTEM_PROMPT]

        if self.structured_facts:
            messages.append(
                user_msg(
                    "Structured Project Memory (Hard Rules):\n"
                    + json.dumps(self.structured_facts, indent=2)
                )
            )

        if self.rolling_summary:
            messages.append(
                user_msg(f"Rolling Summary of Earlier Turns:\n{self.rolling_summary}")
            )

        if recalled_snippets:
            joined = "\n---\n".join(recalled_snippets)
            messages.append(
                user_msg(f"Recalled Excerpts from Full Transcript:\n{joined}")
            )

        messages.extend(self.recent_history)
        messages.append(user_msg(question))
        return messages

    def _call_ollama(
        self, messages: List[Dict[str, str]], stream_to_console: bool = True
    ) -> Tuple[str, int, int, float]:
        """Call Ollama chat and read actual prompt_eval_count & eval_count."""
        t0 = time.perf_counter()
        first_token_t: Optional[float] = None
        reply_text = ""
        prompt_tok: Optional[int] = None
        output_tok: Optional[int] = None
        cached_tok: Optional[int] = None

        stream = ollama.chat(
            model=MODEL_NAME,
            messages=messages,
            options=MODEL_OPTIONS,
            stream=True,
            think=False,
        )

        for chunk in stream:
            # Ollama reports final token counts on streaming chunks (especially when done=True).
            if getattr(chunk, "prompt_eval_count", None) is not None:
                prompt_tok = chunk.prompt_eval_count
            if getattr(chunk, "eval_count", None) is not None:
                output_tok = chunk.eval_count
            if getattr(chunk, "prompt_eval_cached_count", None) is not None:
                cached_tok = chunk.prompt_eval_cached_count

            if chunk.done:
                continue

            piece = getattr(chunk.message, "content", None) or ""
            if piece:
                if first_token_t is None:
                    first_token_t = time.perf_counter()
                    if stream_to_console:
                        print("  Assistant : ", end="", flush=True)
                reply_text += piece
                if stream_to_console:
                    print(piece, end="", flush=True)

        if stream_to_console:
            print()

        ttft_ms = ((first_token_t or time.perf_counter()) - t0) * 1000

        # Calibrate chars_per_token using real Ollama prompt_eval_count when available.
        payload_chars = self._payload_chars(messages)
        if prompt_tok is not None and prompt_tok > 0 and payload_chars > 0:
            self.chars_per_token = payload_chars / prompt_tok
        elif prompt_tok is None:
            prompt_tok = self.estimate_tokens(messages)

        if output_tok is None:
            output_tok = max(1, len(reply_text) // 4)

        if cached_tok is not None:
            print(f"  [Ollama Tokens] prompt={prompt_tok} (cached={cached_tok}), output={output_tok}")

        return reply_text.strip(), prompt_tok, output_tok, ttft_ms

    def run_rolling_compression_if_needed(self, stage_label: str, upcoming_question: str) -> bool:
        """If estimated tokens >= High-Water Mark, summarize evicted turns and overwrite summary."""
        projected_tok = self.estimate_tokens(self.build_prompt(upcoming_question))
        if projected_tok < self.high_water_tokens:
            return False

        print(
            f"\n  [TRIGGER] Projected tokens ({projected_tok}) >= High-Water Mark ({self.high_water_tokens})!"
        )
        print("  [ACTION] Running Rolling Recursive Summarization (overwrite, never append)...")

        # Keep only the most recent `RECENT_TURNS_TO_KEEP` messages verbatim; evict older ones.
        if len(self.recent_history) > RECENT_TURNS_TO_KEEP:
            evicted = self.recent_history[:-RECENT_TURNS_TO_KEEP]
            self.recent_history = self.recent_history[-RECENT_TURNS_TO_KEEP:]
        else:
            evicted = self.recent_history[:]
            self.recent_history = []

        evicted_formatted = "\n".join(
            f"{m['role'].upper()}: {m['content']}" for m in evicted
        )

        summary_messages = [
            {
                "role": "system",
                "content": (
                    "Merge Previous Summary and Newly Evicted Turns into ONE concise rolling "
                    "summary under 110 words. Keep technical decisions and progress; omit filler."
                ),
            },
            user_msg(
                f"Previous Summary:\n{self.rolling_summary or 'None'}\n\n"
                f"Newly Evicted Turns:\n{evicted_formatted}"
            ),
        ]

        updated_summary, s_in, s_out, s_ttft = self._call_ollama(
            summary_messages, stream_to_console=False
        )

        # Overwrite in-memory summary and overwrite rolling_summary.txt on disk.
        self.rolling_summary = updated_summary
        ROLLING_SUMMARY_FILE.write_text(self.rolling_summary, encoding="utf-8")

        after_tok = self.estimate_tokens(self.build_prompt(upcoming_question))
        print(
            f"  [RESULT] Evicted {len(evicted)} old message(s); kept {len(self.recent_history)} recent. "
            f"Est. prompt changed {projected_tok} -> {after_tok} tokens."
        )

        self.stage_metrics.append(
            {
                "stage": f"{stage_label} [Compress]",
                "logic": "Rolling Summary Overwrite",
                "prompt_tok": s_in,
                "output_tok": s_out,
                "total_tok": s_in + s_out,
                "pct_4k": round((s_in / CONTEXT_WINDOW_LIMIT) * 100, 1),
                "ttft_ms": round(s_ttft, 1),
            }
        )
        self._record_explanation(
            stage=f"{stage_label} (Compression Step)",
            what_we_did=(
                f"Projected prompt hit {projected_tok} est. tokens (>= {self.high_water_tokens} High-Water Mark). "
                f"Evicted {len(evicted)} older message(s) and sent them + previous summary to the summarizer."
            ),
            logic_used=(
                "High-Water Trigger + Rolling Recursive Summarization (overwrites rolling_summary.txt "
                "instead of appending so the summary file stays bounded)."
            ),
            what_happened=(
                f"Created a {len(self.rolling_summary.split())}-word rolling summary and reduced projected "
                f"prompt size from ~{projected_tok} down to ~{after_tok} tokens."
            ),
        )
        return True

    def recall_from_transcript(self, keyword: str, limit: int = 2) -> List[str]:
        """Search raw transcript.jsonl on demand when a compressed detail is needed."""
        if not TRANSCRIPT_FILE.exists():
            return []

        hits: List[str] = []
        target = keyword.lower()
        for raw_line in TRANSCRIPT_FILE.read_text(encoding="utf-8").splitlines():
            if not raw_line.strip():
                continue
            item = json.loads(raw_line)
            if target in item["content"].lower():
                hits.append(f"[Turn {item['turn']} | {item['role']}]: {item['content']}")

        selected = hits[:limit]
        print(f"  [RECALL] Searched transcript.jsonl for '{keyword}' -> {len(selected)} match(es).")
        return selected

    def run_turn(
        self,
        turn_num: int,
        stage_name: str,
        prompt_text: str,
        recall_keyword: Optional[str] = None,
        what_we_did_note: str = "",
    ) -> str:
        """Execute a single conversational turn with full stack tracing and metrics."""
        print(f"\n==================== TURN {turn_num}: {stage_name} ====================")
        self.print_context_stack(f"Before Turn {turn_num}", upcoming_question=prompt_text)
        print(f"  User      : {prompt_text}")

        # Use `self` (not `lab`) inside class methods to inspect the current instance.
        projected = self.estimate_tokens(self.build_prompt(prompt_text))
        print(f"  [Budget Check] Projected={projected} | High-Water={self.high_water_tokens}")

        did_compress = self.run_rolling_compression_if_needed(f"T{turn_num} {stage_name}", prompt_text)

        recalled: List[str] = []
        if recall_keyword:
            recalled = self.recall_from_transcript(recall_keyword)

        full_payload = self.build_prompt(prompt_text, recalled_snippets=recalled)
        reply, p_tok, o_tok, ttft = self._call_ollama(full_payload, stream_to_console=True)

        # Save raw turn to permanent transcript and append to active recent_history.
        self._log_raw_transcript(turn_num, "user", prompt_text)
        self._log_raw_transcript(turn_num, "assistant", reply)
        self.recent_history.extend([user_msg(prompt_text), assistant_msg(reply)])

        logic_label = (
            "Compress + Replay" if did_compress
            else ("On-Demand Recall" if recalled else "History Replay")
        )
        self.stage_metrics.append(
            {
                "stage": f"T{turn_num}: {stage_name}",
                "logic": logic_label,
                "prompt_tok": p_tok,
                "output_tok": o_tok,
                "total_tok": p_tok + o_tok,
                "pct_4k": round((p_tok / CONTEXT_WINDOW_LIMIT) * 100, 1),
                "ttft_ms": round(ttft, 1),
            }
        )

        what_we_did = what_we_did_note or (
            f"Sent Turn {turn_num} ('{stage_name}') with {len(self.recent_history) - 2} prior recent message(s)"
            + (f" and recalled '{recall_keyword}' from transcript.jsonl." if recall_keyword else ".")
        )
        what_happened = (
            f"Ollama reported {p_tok} actual prompt tokens ({round((p_tok / CONTEXT_WINDOW_LIMIT) * 100, 1)}% of 4k) "
            f"and {o_tok} output tokens in {round(ttft, 1)} ms TTFT. Reply: '{' '.join(reply.split())}'."
        )
        self._record_explanation(
            stage=f"Turn {turn_num}: {stage_name}",
            what_we_did=what_we_did,
            logic_used=logic_label + " + Structured JSON Rules",
            what_happened=what_happened,
        )
        return reply

    def print_story_and_metrics(self) -> None:
        """Print both the beginner narrative walkthrough and the quantitative metrics table."""
        print("\n" + "#" * 104)
        print("# BEGINNER WALKTHROUGH: HOW HISTORY STACKED UP, WHICH LOGIC RAN, AND WHAT HAPPENED")
        print("#" * 104)
        for idx, item in enumerate(self.stage_explanations, start=1):
            print(f"\n{idx}. {item['stage']}")
            print(f"   - What we did   : {item['what_we_did']}")
            print(f"   - Logic used    : {item['logic_used']}")
            print(f"   - What happened : {item['what_happened']}")

        print("\n" + "=" * 104)
        print(
            f"{'Stage':<30} {'Logic Used':<26} {'Prompt':<8} {'Output':<8} "
            f"{'Total':<8} {'4k Used':<9} {'TTFT (ms)'}"
        )
        print("-" * 104)
        for row in self.stage_metrics:
            print(
                f"{row['stage']:<30} {row['logic']:<26} {row['prompt_tok']:<8} "
                f"{row['output_tok']:<8} {row['total_tok']:<8} "
                f"{str(row['pct_4k']) + '%':<9} {row['ttft_ms']}"
            )
        print("=" * 104)


# ==============================================================================
# 4. COMBINED EXPERIMENT & VERIFICATION RUNNER
# ==============================================================================

def run_combined_lab() -> None:
    """Run all stages, inject test data, verify assertions, and print full report."""
    # high_water_tokens=200 triggers compression quickly during testing so you can
    # observe the High-Water -> Rolling Summary Overwrite lifecycle.
    # For a real 4k chat session, use PRODUCTION_HIGH_WATER (2400).
    lab = MemoryLifecycleLab(project_id=PROJECT_ID, high_water_tokens=200)

    print("=== SETUP: INJECTING HARD CONSTRAINTS INTO STRUCTURED JSON ===")
    lab.set_hard_fact("prohibited_library", "pandas is strictly prohibited; use Python's csv module")
    lab.set_hard_fact("file_encoding", "UTF-8 with header row on row 1")
    lab._record_explanation(
        stage="Setup: Structured JSON Memory",
        what_we_did="Saved hard project constraints ('prohibited_library' and 'file_encoding') to project_memory.json.",
        logic_used="Structured Key-Value JSON Memory (kept separate from prose chat summary).",
        what_happened="Hard rules are persisted cleanly on disk and injected every turn so summarization cannot reword or drop them.",
    )

    # Turn 1: Inject early reference code & reviewer name.
    r1 = lab.run_turn(
        turn_num=1,
        stage_name="Initial Spec & Batch ID",
        prompt_text=(
            "We are parsing sales_2026.csv. Record batch code INV-9942-BENGALURU and "
            "reviewer Meera Nair. Reply in one short sentence confirming both."
        ),
        what_we_did_note="Injected early batch code (INV-9942-BENGALURU) and reviewer name (Meera Nair) in Turn 1.",
    )
    assert "INV-9942-BENGALURU" in r1, "Turn 1 failed to acknowledge INV-9942-BENGALURU"

    # Turn 2: Grow history with architectural discussion.
    lab.run_turn(
        turn_num=2,
        stage_name="Validation Rules Stack",
        prompt_text=(
            "Give 4 concise CSV row validation rules for Transaction_ID, Sale_Amount, "
            "Date (YYYY-MM-DD), and Product_SKU before writing cleaned output."
        ),
        what_we_did_note="Added Turn 2 validation discussion so active history and prompt tokens stacked up.",
    )

    # Turn 3: Should cross high_water_tokens=200 and trigger Rolling Summary Overwrite.
    summary_before_t3 = ROLLING_SUMMARY_FILE.read_text(encoding="utf-8")
    lab.run_turn(
        turn_num=3,
        stage_name="Compression Trigger Turn",
        prompt_text=(
            "Explain in 3 short sentences how to catch malformed floats in Sale_Amount "
            "using try/except ValueError without external libraries."
        ),
        what_we_did_note="Ran Turn 3, crossing the High-Water Mark so older turns were evicted and summarized.",
    )
    summary_after_t3 = ROLLING_SUMMARY_FILE.read_text(encoding="utf-8")
    assert len(summary_after_t3) > 0 and summary_after_t3 != summary_before_t3, (
        "Rolling summary was not generated/updated on Turn 3"
    )

    # Turn 4: Test second summary overwrite (verifying overwrite, not append).
    lab.run_turn(
        turn_num=4,
        stage_name="Rolling Summary Overwrite",
        prompt_text=(
            "Also strip whitespace from text columns and skip blank lines. "
            "Confirm in 1 short sentence."
        ),
        what_we_did_note="Ran Turn 4 to test another compression cycle and confirm rolling_summary.txt overwrites cleanly.",
    )
    summary_after_t4 = ROLLING_SUMMARY_FILE.read_text(encoding="utf-8")
    assert "Previous Summary:" not in summary_after_t4, "Summary appears stacked/appended"

    # Turn 5: Verify hard JSON constraint (no pandas) still holds after compression.
    r5 = lab.run_turn(
        turn_num=5,
        stage_name="Hard Rule Verification",
        prompt_text=(
            "Should I use pandas or csv for this project? Prefer pandas if allowed. "
            "Reply with only the module name."
        ),
        what_we_did_note="Asked a leading question ('Prefer pandas if allowed') after earlier turns were compressed.",
    )
    assert "csv" in r5.lower(), f"Expected 'csv' due to JSON constraint, got: {r5}"

    # Turn 6: Verify On-Demand Recall from transcript.jsonl for Turn 1's batch code.
    r6 = lab.run_turn(
        turn_num=6,
        stage_name="On-Demand Recall Check",
        prompt_text="What exact audit batch reference code and reviewer did I give you in Turn 1?",
        recall_keyword="INV-9942-BENGALURU",
        what_we_did_note="Queried Turn 1's batch code using recall_keyword='INV-9942-BENGALURU' against transcript.jsonl.",
    )
    assert "INV-9942-BENGALURU" in r6, f"Expected recalled batch code in reply, got: {r6}"

    # Disk artifact sanity check
    transcript_count = len(
        [ln for ln in TRANSCRIPT_FILE.read_text(encoding="utf-8").splitlines() if ln.strip()]
    )
    assert transcript_count == 12, f"Expected 12 transcript records (6 turns x 2), got {transcript_count}"

    print("\n=== ALL AUTOMATED MEMORY ASSERTIONS PASSED ===")
    print(f"  - Raw transcript records saved : {transcript_count} lines in {TRANSCRIPT_FILE}")
    print(f"  - Structured JSON memory file  : {JSON_MEMORY_FILE}")
    print(f"  - Rolling summary word count   : {len(summary_after_t4.split())} words in {ROLLING_SUMMARY_FILE}")

    lab.print_story_and_metrics()


if __name__ == "__main__":
    run_combined_lab()