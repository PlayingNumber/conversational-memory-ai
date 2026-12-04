================================================================================
CONTEXT BUDGET & CONVERSATIONAL MEMORY MANAGER (4K WINDOW) — BEGINNER GUIDE
================================================================================

1. THE PROBLEM WE ARE SOLVING
--------------------------------------------------------------------------------
Large Language Models (LLMs) like `gemma4:12b` are STATELESS between calls.
That means the model does not automatically remember earlier turns unless
your Python code builds and sends the relevant context again on each turn.

With a 4,096-token (4k) context window (`num_ctx = 4096`) and up to 512
tokens reserved for generated replies (`num_predict = 512`), your practical
input budget is roughly 3,000-3,200 tokens. Without memory management, four
problems occur:

  a) Context Overflow / Truncation:
     Once total tokens exceed 4,096, older tokens can be crowded out or
     truncated, squeezing room for reasoning and replies.

  b) Context Rot (Attention Dilution):
     Even before hitting 4,096 tokens, replaying long or noisy chat history
     dilutes attention and can cause earlier instructions to be missed.

  c) Sliding Window "Rule Loss":
     Keeping only the last N messages verbatim means early rules (such as
     "do not use pandas; use Python's built-in `csv` module") eventually
     drop off the front of the window.

  d) Growing Summary Files:
     Appending every new summary to a file creates a log that grows without
     bound and eventually exceeds the context budget.


2. HOW THIS SYSTEM SOLVES IT (THE 5-PART ARCHITECTURE)
--------------------------------------------------------------------------------
`MemoryLifecycleLab` combines five mechanisms to keep a 4k window bounded
while preserving rules and historical details:

  1) Full Raw Audit Log (`memory_lab_store/transcript.jsonl`)
     - Every user prompt and assistant response is appended as a JSON record
       with turn number, UTC timestamp, role, and content.
     - Nothing is deleted from `transcript.jsonl` when active chat turns are
       evicted from working memory.

  2) Structured JSON Facts (`memory_lab_store/project_memory.json`)
     - Hard rules and settings (such as `prohibited_library` and
       `file_encoding`) are stored as key-value pairs via `set_hard_fact()`.
     - Because they are injected as structured rules on every turn, prose
       summarization cannot accidentally rewrite or drop them.

  3) High-Water Mark Trigger + Dynamic Token Calibration
     - Before each turn, `estimate_tokens()` estimates prompt size using a
       `chars_per_token` ratio that starts at `4.0` and calibrates from
       Ollama's actual `prompt_eval_count` after responses return.
     - When estimated tokens reach `high_water_tokens` (`2,400` in
       `PRODUCTION_HIGH_WATER`, or `200` in `run_combined_lab()` for quick
       testing), `run_rolling_compression_if_needed()` triggers compression.

  4) Rolling Recursive Summarization (Overwrite, Never Append)
     - During compression, messages older than `RECENT_TURNS_TO_KEEP` (`2`
       messages) are evicted from `recent_history` and merged with the
       previous `rolling_summary` into a single concise summary (target under
       110 words).
     - The new summary overwrites `self.rolling_summary` and
       `memory_lab_store/rolling_summary.txt` (never appended), lowering
       active prompt tokens toward the low-water target (`1,200` in
       `PRODUCTION_LOW_WATER`).

  5) On-Demand Recall (`recall_from_transcript()`)
     - Compression summaries are lossy and may omit specific codes, names, or
       details from earlier turns.
     - When a `recall_keyword` is supplied, `recall_from_transcript()`
       searches `transcript.jsonl` case-insensitively and attaches matching
       excerpts into the prompt for that turn.


3. STEP-BY-STEP FLOW OF A CONVERSATION TURN
--------------------------------------------------------------------------------
Each call to `run_turn()` follows this sequence:

  Step 1: Print a context stack snapshot, check estimated tokens against
          `high_water_tokens`, and run `run_rolling_compression_if_needed()`
          if the threshold is met.

  Step 2: If `recall_keyword` is provided, search `transcript.jsonl` via
          `recall_from_transcript()` to collect matching excerpts.

  Step 3: Assemble the prompt in priority order via `build_prompt()`:
          [SYSTEM_PROMPT]
            -> [Structured Project Memory (Hard Rules)]
            -> [Rolling Summary of Earlier Turns]
            -> [Recalled Excerpts from Full Transcript (if any)]
            -> [Recent Verbatim Turns (`recent_history`)]
            -> [Current User Question]

  Step 4: Call `ollama.chat()` with `stream=True` and `think=False`, stream
          output chunks, read `prompt_eval_count` and `eval_count` (plus
          optional `prompt_eval_cached_count`), recalibrate `chars_per_token`,
          and measure Time To First Token (`TTFT (ms)`).

  Step 5: Append the user and assistant messages to `transcript.jsonl`, append
          both to `recent_history`, and record metrics and stage notes.


4. UNDERSTANDING THE WALKTHROUGH & METRICS REPORT
--------------------------------------------------------------------------------
At the end of `run_combined_lab()`, `print_story_and_metrics()` prints:

  A) Beginner Walkthrough:
     For each stage (Setup, turns, and any `[Compress]` step), shows:
     - What we did
     - Logic used
     - What happened

  B) Metrics Table Columns:
     - Stage     : Turn name or `<stage> [Compress]` when compression ran.
     - Logic Used: `Rolling Summary Overwrite`, `Compress + Replay`,
                   `On-Demand Recall`, or `History Replay` (plus JSON rules).
     - Prompt    : Prompt tokens from Ollama (`prompt_eval_count`), with
                   `estimate_tokens()` used only as a fallback.
     - Output    : Generated tokens from Ollama (`eval_count`), with a
                   character-length fallback if unavailable.
     - Total     : `Prompt + Output` tokens for that step.
     - 4k Used   : `(Prompt / 4096) * 100`, rounded to one decimal place.
     - TTFT (ms) : Elapsed milliseconds from request start until the first
                   non-empty response token arrived.


5. HOW TO EXPERIMENT AND TEST DIFFERENT POSSIBILITIES
--------------------------------------------------------------------------------
Modify one setting at a time in `src/memory_lifecycle_lab.py` and re-run:

  - Change `high_water_tokens` in `run_combined_lab()`:
    Try a high value (such as `5000`) to see prompt tokens climb without
    compression, `200` to trigger compression early in the test run, or
    `PRODUCTION_HIGH_WATER` (`2400`) for a real 4k budget.

  - Change `RECENT_TURNS_TO_KEEP`:
    Adjust how many recent messages stay verbatim in `recent_history` after
    eviction and compare continuity against prompt token count.

  - Test recall vs. no recall:
    Remove or change `recall_keyword="INV-9942-BENGALURU"` on Turn 6 to see
    whether an evicted detail from Turn 1 is still answered when not
    explicitly recalled.

  - Update or add rules with `set_hard_fact()`:
    Call `lab.set_hard_fact(...)` with a new key or updated rule to see
    `project_memory.json` and subsequent prompts reflect the change.

  - Inspect files in `memory_lab_store/`:
    Review `transcript.jsonl`, `project_memory.json`, and
    `rolling_summary.txt` after execution to verify disk state.