from ollama import chat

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


available_functions = {
    'addition': addition,
    'subtraction': subtraction,
    'multiplication': multiplication,
    'square': square,
}


def run_agent(user_question, max_steps=10):
    messages = [
    {'role': 'system', 'content': 
        'You are a math assistant. Solve problems ONE STEP AT A TIME. '
        'Call only ONE tool per step. Wait for the result before the next step. '
        'Give short direct answers. No LaTeX.'},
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
    question = input("Ask a math question: ")
    answer = run_agent(question)
    print(f"\nAnswer: {answer}")