from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage

@tool
def add(a: float, b: float) -> float:
    """Add two numbers."""
    return a + b

@tool
def multiply(a: float, b: float) -> float:
    """Multiply two numbers."""
    return a * b

@tool
def get_temperature(city: str) -> float:
    """Retrieve simulated temperature of a city."""
    temperatures = {
        "bangalore": 25,
        "bengaluru": 25,
        "mumbai": 30,
        "delhi": 20
    }
    return temperatures[city.lower()]

llm = ChatOllama(model="qwen3:0.6b", temperature=0, reasoning=False)

tools = {
    "add": add,
    "multiply": multiply,
    "get_temperature": get_temperature
}

llm_with_tools = llm.bind_tools(list(tools.values()))

messages = [
    SystemMessage(content="""
    Always use tools.
    Request independent tools together.
    Wait for tool results before dependent calculations.
    Never assume tool results.
    """),
    HumanMessage(content="What is 10 multiplied by 3 and what is the temperature of bangalore?")
]

response = llm_with_tools.invoke(messages)
messages.append(response)

for call in response.tool_calls:
    result = tools[call["name"]].invoke(call)
    messages.append(result)
    print("Tool Result:", result.content)


# llm.invoke(messages)