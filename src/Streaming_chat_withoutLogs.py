import ollama

MODEL = "gemma4:12b"

# Model runtime options passed to Ollama on each chat request
OPTIONS = {
    "temperature": 0,      # Deterministic output (0 = greedy/most likely token)
    "seed": 42,            # Fixed seed for reproducibility
    "num_ctx": 4096,       # Context window size (in tokens)
    "num_predict": 512,    # Max tokens to generate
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

    # Streaming state trackers for this turn
    thinking_text = ""
    response_text = ""
    printed_thinking_header = False
    printed_answer_header = False

    # Start streaming response chunks from Ollama
    stream = ollama.chat(
        model=MODEL,
        messages=messages,
        options=OPTIONS,
        stream=True,
        think=False,  # Disables thinking/reasoning tokens
    )

    for chunk in stream:
        # Skip the final empty/summary marker chunk
        if chunk.done:
            continue

        msg = chunk.message
        thinking = getattr(msg, "thinking", None) or ""
        content = getattr(msg, "content", None) or ""

        # Stream reasoning tokens as they arrive (if enabled)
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