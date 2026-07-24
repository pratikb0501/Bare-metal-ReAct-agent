# Bare-Metal Agent

A ReAct agent built from scratch — no LangChain, no LangGraph, no frameworks. Just a Python `while` loop that lets the LLM **decide what to do, one step at a time.**

The agent has access to **math, web search, date/time, and file reading** tools. It picks the right tool for each question, chains results across multiple steps, **remembers conversations within a session, and persists key facts across sessions.** The model controls the flow, not the code.

---

## What it does

Give it any question. The agent reasons through it step by step, picking the right tools, and stops when it has the answer:

**Math (multi-step calculation):**
```
Ask a question: what is 9 + 2 * 8 - 8

  Step 1: multiplication({'a': 2, 'b': 8}) = 16
  Step 2: addition({'b': 16, 'a': 9}) = 25
  Step 3: subtraction({'a': 25, 'b': 8}) = 17
  Step 4: Final answer

Answer: The final answer is 17.
```

**Web search (real-time information):**
```
Ask a question: who won the NBA finals in 2026?

  Step 1: web_search({'query': 'NBA finals 2026 winner'}) = ...Knicks defeated Spurs...
  Step 2: Final answer

Answer: The New York Knicks won the 2026 NBA Finals.
```

**Multi-tool (different tools in one query):**
```
Ask a question: what is today's date and who is the current president?

  Step 1: get_current_datetime({}) = 2026-07-22 22:01:08
  Step 1: web_search({'query': 'current president of the United States'}) = ...Donald Trump...
  Step 2: Final answer

Answer: Today's date is July 22, 2026. The current president is Donald Trump.
```

The model picks the right tool for each part of the question without being told — date question uses the date tool, factual question uses web search.

**Short-term memory (within one session):**
```
You: what is the square of 7?
  Step 1: square({'a': 7}) = 49
Agent: The square of 7 is 49.

You: add 10 to that
  Step 1: addition({'a': 49, 'b': 10}) = 59
Agent: Adding 10 to the square of 7 gives us 59.

You: what was my first question?
Agent: Your first question was about the square of 7.
```

The agent knows "that" means 49 and remembers your first question — because the shared messages list persists across turns.

**Long-term memory (across sessions):**
```
SESSION 1:
You: my name is Pratik and I work at XYZ Corp
You: quit
  Saving memories...
  Saved 2 memories to memory.json

SESSION 2 (new run):
  Loaded memories from previous sessions.
You: what is my name?
Agent: Your name is Pratik.
```

The agent extracted key facts ("name is Pratik", "works at XYZ Corp") from the conversation, saved them to disk, and loaded them on the next run.

---

## The ReAct Loop

```mermaid
flowchart TD
    A[User question] --> B[LLM thinks + picks a tool]
    B --> C{Tool call?}
    C -->|yes| D{Which tool?}
    D -->|math| E[addition / subtraction /<br/>multiplication / division / square]
    D -->|search| F[web_search<br/>DuckDuckGo]
    D -->|date| G[get_current_datetime]
    D -->|file| H[read_file]
    E --> I[Add result to messages]
    F --> I
    G --> I
    H --> I
    I --> B
    C -->|no, just text| J[Return final answer]

    style A fill:#e8f4fd,stroke:#2e75b6
    style B fill:#fff3cd,stroke:#b8860b
    style D fill:#fff3cd,stroke:#b8860b
    style E fill:#eafaf1,stroke:#1e8449
    style F fill:#eafaf1,stroke:#1e8449
    style G fill:#eafaf1,stroke:#1e8449
    style H fill:#eafaf1,stroke:#1e8449
    style J fill:#eafaf1,stroke:#1e8449
```

The model picks the right tool based on the question — math tools for calculations, web search for current facts, date/time for temporal questions, file reader for documents. The loop continues until the model responds with text instead of a tool call.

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

| Tool | What it does | When the model uses it |
|------|-------------|----------------------|
| `addition(a, b)` | Add two numbers | Math questions |
| `subtraction(a, b)` | Subtract two numbers | Math questions |
| `multiplication(a, b)` | Multiply two numbers | Math questions |
| `division(a, b)` | Divide two numbers | Math questions |
| `square(a)` | Square a number | Math questions |
| `web_search(query)` | Search the internet for current information | Facts, news, recent events |
| `get_current_datetime()` | Get current date and time | "What day is it?", scheduling |
| `read_file(filepath)` | Read contents of a text file | Document analysis |

The model picks which tool to use based on the question — no routing code needed. With 8 tools, the model handles selection reliably.

---

## Memory

The agent has two layers of memory:

```mermaid
flowchart TD
    subgraph SHORT["Short-term memory (one session)"]
        S1[User message] --> S2[Append to shared<br/>messages list]
        S2 --> S3[Model sees full<br/>conversation history]
        S3 --> S4[Agent responds<br/>with full context]
    end

    subgraph LONG["Long-term memory (across sessions)"]
        L1[User types 'quit'] --> L2[LLM extracts key facts<br/>from conversation]
        L2 --> L3[Save to memory.json]
        L4[Agent starts] --> L5[Load memory.json]
        L5 --> L6[Inject facts into<br/>system prompt]
    end

    style SHORT fill:#e8f4fd,stroke:#2e75b6
    style LONG fill:#eafaf1,stroke:#1e8449
```

| Type | How it works | Survives quit? |
|------|-------------|----------------|
| **Short-term** | Shared messages list grows each turn — model reads full history | No — lives in RAM |
| **Long-term** | LLM extracts facts → saved to JSON → loaded on next run | Yes — lives on disk |

### How long-term memory works

```
SAVE (on quit):
  conversation → LLM → ["User name is Pratik", "Works at XYZ Corp"] → memory.json

LOAD (on start):
  memory.json → inject into system prompt → agent "remembers"
```

This is the same pattern as RAG — but instead of searching company documents, you're searching the agent's own past conversations.

---

## Safety guards

The agent has four layers of protection against failures and runaway execution:

```mermaid
flowchart TD
    A[Tool call received] --> B{Tool exists?}
    B -->|no| C[Send error to model<br/>model picks different tool]
    B -->|yes| D{Duplicate action?}
    D -->|yes| E[Skip and tell model<br/>'try a different approach']
    D -->|no| F{Execution succeeds?}
    F -->|no| G[Catch error<br/>send error to model as observation]
    F -->|yes| H[Return result to model]
    C --> I{Max steps reached?}
    E --> I
    G --> I
    H --> I
    I -->|yes| J[Graceful exit<br/>'couldn't complete in allowed steps']
    I -->|no| K[Continue loop]

    style C fill:#fde8e8,stroke:#c0392b
    style E fill:#fde8e8,stroke:#c0392b
    style G fill:#fde8e8,stroke:#c0392b
    style J fill:#fff3cd,stroke:#b8860b
    style H fill:#eafaf1,stroke:#1e8449
    style K fill:#eafaf1,stroke:#1e8449
```

| Guard | What it catches | What happens |
|-------|----------------|--------------|
| **Unknown tool** | Model requests a tool that doesn't exist | Error sent back as observation — model adapts and picks another tool |
| **Duplicate action** | Model calls the same tool with the same arguments twice | Skipped — model told "you already tried this, try a different approach" |
| **Execution error** | Tool crashes (division by zero, file not found, timeout) | Exception caught, error sent back — model retries or adjusts |
| **Max steps** | Loop exceeds 10 iterations | Graceful exit with partial answer instead of infinite loop |

The key principle: **errors are observations, not crashes.** Every failure is sent back to the model as information it can use to adapt its approach. The agent self-corrects instead of dying.

### Real example of error recovery

```
Ask a question: what is the square of 6 plus 10?

  Step 1: square({'a': 6}) = 36
  Step 1: addition failed: can only concatenate str to str   ← guard caught it
  Step 2: addition({'b': 10, 'a': 36}) = 46                 ← model retried, succeeded
  Step 3: Final answer

Answer: The square of 6 plus 10 is 46.
```

Without the guard, this would have crashed. Instead, the model saw the error, retried with correct arguments, and got the right answer.

---

## Tech stack

| Component | Choice |
|-----------|--------|
| LLM | qwen2.5:7b (Ollama, local) |
| Web search | ddgs (DuckDuckGo, no API key) |
| Framework | None — bare Python |
| Tool calling | Ollama's native tool calling |

Runs **fully local and free** — no API keys, no cloud services.

---

## Setup

```bash
ollama pull qwen2.5:7b
pip install ollama ddgs
python agent.py
```

## Project structure

```
.
├── agent.py         # the full agent with ReAct loop, tools, guards, and memory
├── memory.json      # persisted long-term memories (auto-generated)
└── README.md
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
- The model selects the right tool from 8 options based on the question — no routing code needed
- Multi-tool queries (date + web search in one question) work naturally in the loop
- Web search gives the agent access to real-time information beyond its training data
- Short-term memory is just a shared messages list that persists across turns
- Long-term memory is LLM fact extraction → JSON file → injected into system prompt on next run
- Long-term memory is conceptually the same pattern as RAG — retrieve relevant facts and inject into context
- The model controls the flow; your code just provides the loop, tools, and memory

Built as part of a self-directed AI engineering track — understanding the bare-metal agent loop before using frameworks like LangGraph.