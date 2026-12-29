from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, ToolMessage

def add(a: int, b: int) -> int:
    """add two numbers."""
    return a + b

def multiply(a: int, b: int) -> int:
    """Multiply two numbers."""
    return a * b

llm = ChatOllama(model="qwen3:0.6b", temperature=0, reasoning=False)

# Tool binding
llm_with_tools = llm.bind_tools([add, multiply])

messages = [HumanMessage(content="What is 25 multiplied by 10?")]

response = llm_with_tools.invoke(messages)
messages.append(response)

# # Tool execution
for call in response.tool_calls:
    print("=>:", call['args'])

    if call["name"] == "add":
        result = add(**call["args"])

    elif call["name"] == "multiply":
        result = multiply(**call["args"])

    print("Tool Result:", result)
    messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))


for message in messages:
    print(f"{message.type}=> {message.content}")
    # pretty_print(message.metadata)

# Final response 
response = llm.invoke(messages)
print("Final Answer:", response.content)