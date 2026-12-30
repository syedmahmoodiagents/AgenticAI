import requests
from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage

@tool
def add(a: float, b: float) -> float:
    """Add two numbers."""
    return a + b

@tool
def multiply(a: float, b: float) -> float:
    """Multiply two numbers."""
    return a * b

@tool
def subtract(a: float, b: float) -> float:
    """Subtract two numbers."""
    return a - b

@tool
def divide(a: float, b: float) -> float:
    """Divide two numbers."""
    return a / b

@tool
def get_temperature(city: str) -> float:
    """Get the current temperature of a city in Celsius."""

    url = f"https://wttr.in/{city}?format=j1"

    response = requests.get(url, timeout=15)
    response.raise_for_status()
    data = response.json()

    return float(data["current_condition"][0]["temp_C"])


llm = ChatOllama(
    model="qwen3:0.6b",
    temperature=0,
    reasoning=False
)

calculation_agent = create_agent(
    model=llm,
    tools=[add, multiply, subtract, divide],
    system_prompt="""
    You are a calculation agent.
    Always use mathematical tools.
    Wait for dependent tool results.
    Return only the numerical result.
    """
)

api_agent = create_agent(
    model=llm,
    tools=[get_temperature],
    system_prompt="""
    You are an external API agent.
    Always use tools to retrieve information.
    Never assume API results.
    Return only the numerical result.
    """
)

import asyncio

async def main():

    result1, result2 = await asyncio.gather(

        calculation_agent.ainvoke(
            {"messages": [
                HumanMessage(content="Multiply 10 by 3")
            ]}
        ),

        api_agent.ainvoke(
            {"messages": [
                HumanMessage(content="Get temperature of Bangalore")
            ]}
        )
    )

    print("Calculation:", result1["messages"][-1].content)
    print("Temperature:", result2["messages"][-1].content)

asyncio.run(main())