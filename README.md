# Bare-Metal Agent

A ReAct agent built from scratch — no LangChain, no LangGraph, no frameworks. Just a Python `while` loop that lets the LLM **decide what to do, one step at a time.**

The key difference from basic tool calling: the model sees the result of each step before deciding the next one. It controls the flow, not the code.

---

## What it does

Give it a math problem. The agent reasons through it step by step, calling tools as needed, and stops when it has the answer:

```
Ask a math question: what is 9 + 2 * 8 - 8

  Step 1: multiplication({'a': 2, 'b': 8}) = 16
  Step 2: addition({'b': 16, 'a': 9}) = 25
  Step 3: subtraction({'a': 25, 'b': 8}) = 17
  Step 4: Final answer

Answer: The final answer is 17.
```

Four steps, correct BODMAS order, model decided when to stop. No step count was hardcoded — the model controlled the entire flow.

---

## The ReAct Loop

```mermaid
flowchart TD
    A[User question] --> B[LLM thinks + picks a tool]
    B --> C{Tool call?}
    C -->|yes| D[Execute tool]
    D --> E[Add result to messages]
    E --> B
    C -->|no, just text| F[Return final answer]

    style A fill:#e8f4fd,stroke:#2e75b6
    style B fill:#fff3cd,stroke:#b8860b
    style D fill:#eafaf1,stroke:#1e8449
    style F fill:#eafaf1,stroke:#1e8449
```

The loop continues until the model responds with text instead of a tool call — that's the model saying "I'm done."

---

## Why this is different from basic tool calling

```mermaid
flowchart LR
    subgraph BASIC["Basic tool calling"]
        B1[LLM call 1<br/>plan ALL tools upfront] --> B2[execute all] --> B3[LLM call 2<br/>final answer]
    end

    subgraph AGENT["Agent loop (this project)"]
        A1[LLM call<br/>pick ONE tool] --> A2[execute] --> A3[LLM sees result<br/>picks next tool] --> A4[execute] --> A5[LLM sees result<br/>decides to answer]
    end

    style BASIC fill:#fde8e8,stroke:#c0392b
    style AGENT fill:#eafaf1,stroke:#1e8449
```

| | Basic tool calling | Agent loop |
|---|---|---|
| Steps decided | All upfront before seeing results | One at a time after seeing each result |
| Number of LLM calls | Always exactly 2 | Variable — model decides |
| Who controls flow | Your code (hardcoded) | The model (adaptive) |
| Error recovery | None | Can retry, adjust approach |

The crucial difference: **the model sees the result of step 1 before deciding step 2.** This enables adaptive, multi-step reasoning.

### Example where basic tool calling fails

```
Question: "what is the square of (3 + 4)?"

BASIC — must plan everything upfront:
  LLM returns: [square(3), addition(3, 4)]   ← wrong! squared 3 instead of 7

AGENT — one step at a time:
  step 1: addition(3, 4) = 7                  ← parenthesis first
  step 2: model SEES 7 → square(7) = 49      ← squares the right number
  answer: 49                                   ← correct!
```

---

## The core code (~15 lines)

The entire agent loop:

```python
for step in range(max_steps):
    response = chat(model, messages, tools)
    messages.append(response.message)

    if not response.message.tool_calls:
        break  # model decided it's done

    for tool_call in response.message.tool_calls:
        name = tool_call.function.name
        args = tool_call.function.arguments
        result = available_functions[name](**args)
        messages.append({'role': 'tool', 'content': str(result)})
```

That's it. A loop, a break condition, and tool execution. Everything else is just the tool definitions.

---

## Available tools

| Tool | What it does |
|------|-------------|
| `addition(a, b)` | Add two numbers |
| `subtraction(a, b)` | Subtract two numbers |
| `multiplication(a, b)` | Multiply two numbers |
| `division(a, b)` | Divide two numbers |
| `square(a)` | Square a number |

---

## Safety guards

- **Max steps:** loop runs at most 10 iterations to prevent infinite loops
- **Unknown tool check:** if the model requests a tool that doesn't exist, it won't crash
- **System prompt:** instructs model to work one step at a time

---

## Tech stack

| Component | Choice |
|-----------|--------|
| LLM | qwen2.5:7b (Ollama, local) |
| Framework | None — bare Python |
| Tool calling | Ollama's native tool calling |

Runs **fully local and free**.

---

## Setup

```bash
ollama pull qwen2.5:7b
pip install ollama
python agent.py
```

---

## The progression

This project is part of a series building toward full AI agents:

| Project | What it demonstrates |
|---------|---------------------|
| [Math Assistant](https://github.com/pratikb0501/Math-assistant-with-tool-calling) | Basic tool calling — 2 fixed LLM calls |
| **Bare-Metal Agent** (this repo) | ReAct loop — variable steps, model controls flow |
| [Agentic RAG](https://github.com/pratikb0501/Agentic-RAG) | Agent + RAG — self-evaluating retrieval with LangGraph |

---

## What I learned

- The ReAct pattern: think → act → observe → repeat
- The critical difference between fixed tool calling and an adaptive agent loop
- Why seeing results before deciding the next step enables better multi-step reasoning
- How a simple `while` loop with a break condition implements the full agent pattern
- The model controls the flow; your code just provides the loop and tools

Built as part of a self-directed AI engineering track — understanding the bare-metal agent loop before using frameworks like LangGraph.
