from ollama import chat
from datetime import datetime
from ddgs import DDGS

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


def run_agent(user_question, max_steps=10):
    messages = [
    {'role': 'system', 'content': 
        'You are a helpful assistant with access to tools. '
        'Use tools when you need information you dont have. '
        'Work ONE STEP AT A TIME. Give short direct answers.'},
    {'role': 'user', 'content': user_question}
]

    for step in range(max_steps):
        response = chat(
            model='qwen2.5:7b',
            messages=messages,
            tools=available_functions.values()
        )
        messages.append(response.message)

        if not response.message.tool_calls:
            print(f"\n  Step {step + 1}: Final answer")
            break

        # execute each tool call
        for tool_call in response.message.tool_calls:
            name = tool_call.function.name
            args = tool_call.function.arguments
            print(f"  DEBUG: name={name}, args={args}, types={type(args)}")
            result = available_functions[name](**args)
            print(f"  Step {step + 1}: {name}({args}) = {result}")
            messages.append({'role': 'tool', 'content': str(result)})

    return response.message.content


if __name__ == "__main__":
    question = input("Ask a question: ")
    answer = run_agent(question)
    print(f"\nAnswer: {answer}")