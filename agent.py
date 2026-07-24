from ollama import chat
from datetime import datetime
from ddgs import DDGS
import json
import os

MEMORY_FILE = "memory.json"

def save_memories(messages):
    # convert messages to clean readable text
    conversation = ""
    for msg in messages:
        if isinstance(msg, dict):
            role = msg.get('role', 'unknown')
            content = msg.get('content', '')
        else:
            role = getattr(msg, 'role', 'unknown')
            content = getattr(msg, 'content', '')
        
        if role in ('user', 'assistant') and content:
            conversation += f"{role}: {content}\n"

    extraction_prompt = [
        {"role": "system", "content": 
            "Extract important facts about the user from this conversation. "
            "Return ONLY a JSON array of short fact strings. "
            "Skip small talk and one-time questions. "
            'Example: ["User name is Pratik", "User works at Acme Corp"]'},
        {"role": "user", "content": conversation}
    ]
    
    response = chat(model='qwen2.5:7b', messages=extraction_prompt)
    
    existing = []
    if os.path.exists(MEMORY_FILE):
        with open(MEMORY_FILE, 'r') as f:
            existing = json.load(f)
    
    try:
        raw = response.message.content.strip()
        # strip markdown fences if present
        raw = raw.replace("```json", "").replace("```", "").strip()
        new_memories = json.loads(raw)
        if isinstance(new_memories, list):
            existing.extend(new_memories)
            existing = list(set(existing))
    except json.JSONDecodeError:
        print("  Could not extract memories")
        return
    
    with open(MEMORY_FILE, 'w') as f:
        json.dump(existing, f, indent=2)
    
    print(f"  Saved {len(new_memories)} memories to {MEMORY_FILE}")

def load_memories():
    if os.path.exists(MEMORY_FILE):
        with open(MEMORY_FILE, 'r') as f:
            memories = json.load(f)
        if memories:
            return "What you know about this user from past conversations:\n" + "\n".join(f"- {m}" for m in memories)
    return ""

def addition(a: int, b: int) -> int:
    """Add two numbers"""
    return a + b

def subtraction(a: int, b: int) -> int:
    """Subtract two numbers"""
    return a - b

def multiplication(a: int, b: int) -> int:
    """Multiply two numbers"""
    return a * b

def square(a: int) -> int:
    """Square a number"""
    return a * a

def web_search(query: str) -> str:
    results = DDGS().text(query, max_results=3)
    if not results:
        return "No results found."
    output = ""
    for r in results:
        output += f"Title: {r['title']}\n{r['body']}\n\n"
    return output

def get_current_datetime() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def read_file(filepath: str) -> str:
    try:
        with open(filepath, 'r') as f:
            return f.read()
    except FileNotFoundError:
        return f"Error: file '{filepath}' not found."


available_functions = {
    'addition': addition,
    'subtraction': subtraction,
    'multiplication': multiplication,
    'square': square,
    'web_search': web_search,
    'get_current_datetime': get_current_datetime,
    'read_file': read_file,
}


def run_agent(messages, max_steps=10):
    action_history = []

    for step in range(max_steps):
        response = chat(
            model='qwen2.5:7b',
            messages=messages,
            tools=available_functions.values()
        )
        messages.append(response.message)

        if not response.message.tool_calls:
            print(f"  Step {step + 1}: Final answer")
            break

        for tool_call in response.message.tool_calls:
            name = tool_call.function.name
            args = tool_call.function.arguments
            action = (name, str(args))

            if name not in available_functions:
                print(f"  Step {step + 1}: Unknown tool '{name}', skipping")
                messages.append({'role': 'tool', 'content': f"Error: tool '{name}' does not exist."})
                continue

            if action in action_history:
                print(f"  Step {step + 1}: Duplicate action, skipping")
                messages.append({'role': 'tool', 'content': 'You already tried this. Try a different approach.'})
                continue

            action_history.append(action)

            try:
                result = available_functions[name](**args)
                print(f"  Step {step + 1}: {name}({args}) = {result}")
            except Exception as e:
                result = f"Error: {str(e)}"
                print(f"  Step {step + 1}: {name} failed: {e}")

            messages.append({'role': 'tool', 'content': str(result)})

    else:
        print(f"\n  Max steps ({max_steps}) reached")
        return "I couldn't complete the task in the allowed steps."

    return response.message.content


if __name__ == "__main__":
    memory_context = load_memories()
    system_content = (
        'You are a helpful assistant with access to tools. '
        'Use tools when you need information you dont have. '
        'Work ONE STEP AT A TIME. Give short direct answers.'
    )
    if memory_context:
        system_content += f"\n\n{memory_context}"
        print("Loaded memories from previous sessions.")

    messages = [
        {'role': 'system', 'content': system_content},
    ]

    print("Agent ready. Type 'quit' to exit.\n")

    while True:
        question = input("You: ")
        if question.lower() == 'quit':
            print("\nSaving memories...")
            save_memories(messages)
            break

        messages.append({'role': 'user', 'content': question})
        answer = run_agent(messages)
        print(f"Agent: {answer}\n")