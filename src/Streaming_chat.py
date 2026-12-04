import time
import ollama

MODEL = "gemma4:12b"

# Model runtime options passed to Ollama on each chat request
OPTIONS = {
    "temperature": 0,      # Deterministic output (0 = greedy/most likely token)
    "seed": 42,            # Fixed seed for reproducibility
    "num_ctx": 4096,      # Context window size (in tokens)
    "num_predict": 512,   # Max tokens to generate (higher than 512 so thinking doesn't starve the final answer)
}

# Conversation history in Ollama chat format: [{"role": "user" | "assistant", "content": "..."}]
messages = []

print(f"✅ Loaded: {MODEL}")
print("Type 'exit' to quit.\n")

while True:
    # Read user prompt from stdin
    user_input = input("👤 You: ")

    # Allow clean exit regardless of surrounding spaces or capitalization
    if user_input.strip().lower() == "exit":
        break

    # Append the new user turn to the conversation history
    messages.append({"role": "user", "content": user_input})

    print("\n🤔 Thinking...")

    # Timing and streaming state trackers for this turn
    start_time = time.perf_counter()
    first_token_time = None
    thinking_text = ""
    response_text = ""
    final_chunk = None
    printed_thinking_header = False
    printed_answer_header = False

    # Start streaming response chunks from Ollama
    # Tip: If your model/Ollama version supports it and you want no reasoning tokens,
    # you can pass `think=False` to `ollama.chat(...)`.
    stream = ollama.chat(
        model=MODEL,
        messages=messages,
        options=OPTIONS,
        stream=True,
        think=False,  # Disables thinking/reasoning tokens
    )

    for chunk in stream:
        # Keep the last chunk because Ollama attaches final token/timing stats there
        final_chunk = chunk

        # Skip the final empty/summary marker chunk
        if chunk.done:
            continue

        msg = chunk.message
        # Thinking/reasoning models may emit chain-of-thought in `msg.thinking`
        # and the final user-facing answer in `msg.content`
        thinking = getattr(msg, "thinking", None) or ""
        content = getattr(msg, "content", None) or ""

        # Record Time To First Token (TTFT) on the first non-empty thinking or content token
        if (thinking or content) and first_token_time is None:
            first_token_time = time.perf_counter()

        # Stream reasoning tokens as they arrive
        if thinking:
            if not printed_thinking_header:
                print("\n💭 Thought: ", end="", flush=True)
                printed_thinking_header = True
            thinking_text += thinking
            print(thinking, end="", flush=True)

        # Stream final answer tokens as they arrive
        if content:
            if not printed_answer_header:
                print("\n🤖 Assistant: ", end="", flush=True)
                printed_answer_header = True
            response_text += content
            print(content, end="", flush=True)

    print("\n")

    # Only save an assistant turn when content was actually generated;
    # otherwise pop the unanswered user turn so history stays clean
    if response_text:
        messages.append({"role": "assistant", "content": response_text})
    else:
        messages.pop()

    # Print performance metrics for the completed turn
    print("📊 Metrics")
    print("-" * 50)

    if first_token_time is not None:
        print(f"TTFT: {first_token_time - start_time:.3f}s")

    if final_chunk is not None:
        # Use `is not None` rather than truthiness so a count of 0 is still printed
        if final_chunk.prompt_eval_count is not None:
            print(f"Prompt Tokens: {final_chunk.prompt_eval_count}")

        if final_chunk.eval_count is not None:
            print(f"Generated Tokens: {final_chunk.eval_count}")

        # `eval_duration` is reported in nanoseconds by Ollama
        if final_chunk.eval_duration:
            duration = final_chunk.eval_duration / 1_000_000_000
            print(f"Generation Time: {duration:.2f}s")

            if duration > 0 and final_chunk.eval_count is not None:
                print(f"Tokens/sec: {final_chunk.eval_count / duration:.2f}")

    print("-" * 50)
    print()