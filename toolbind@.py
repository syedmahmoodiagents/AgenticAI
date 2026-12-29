from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage

@tool
def multiply(a: int, b: int) -> int:
    """Multiply two numbers."""
    return a * b

llm = ChatOllama(model="qwen3:0.6b", temperature=0, reasoning=False)

# Tool binding
llm_with_tools = llm.bind_tools([multiply])

messages = [HumanMessage(content="What is 25 multiplied by 10?")]

# Tool calling
response = llm_with_tools.invoke(messages)
messages.append(response)

# Tool execution
for call in response.tool_calls:
    result = multiply.invoke(call)

    print("Tool Result:", result.content)
    messages.append(result)

# print("Messages:", messages)

# Final response
response = llm.invoke(messages)
print("Final Answer:", response.content)