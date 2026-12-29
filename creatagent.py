# from unittest import result

import requests
from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain.agents import create_agent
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
    """Get the current temperature of a city in Celsius."""
    url = f"https://wttr.in/{city}?format=j1"

    response = requests.get(url, timeout=15)
    data = response.json()

    return float(data["current_condition"][0]["temp_C"])

llm = ChatOllama(model="qwen3:0.6b", temperature=0, reasoning=False)

agent = create_agent(
    model=llm,
    tools=[add, multiply, get_temperature],
    system_prompt="""
    Always use tools.
    Request independent tools together.
    Wait for tool results before dependent calculations.
    Never assume tool results.
    """
)

result = agent.invoke(
    {"messages": [
        HumanMessage(content="What is 10 multiplied by 3 and what is the temperature of Bangalore?")
    ]},
)

# print(result['messages'][-1].content)

for message in result["messages"]:
    message.pretty_print()
