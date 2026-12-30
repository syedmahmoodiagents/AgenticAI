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
def get_temperature(city: str) -> float:
    """Get the current temperature of a city in Celsius."""

    url = f"https://wttr.in/{city}?format=j1"

    response = requests.get(url, timeout=15)
    response.raise_for_status()
    data = response.json()

    return float(data["current_condition"][0]["temp_C"])


llm = ChatOllama(model="qwen3:0.6b", temperature=0, reasoning=False)

calculation_agent = create_agent(
    model=llm,
    tools=[add, multiply],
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

@tool
def calculation_worker(question: str) -> str:
    """Delegate all mathematical tasks to the calculation agent."""

    print("Calculation Agent Invoked:", question)

    result = calculation_agent.invoke(
        {"messages": [HumanMessage(content=question)]}
    )

    return result["messages"][-1].content


@tool
def api_worker(question: str) -> str:
    """Delegate weather and external API tasks to the API agent."""

    print("API Agent Invoked:", question)

    result = api_agent.invoke(
        {"messages": [HumanMessage(content=question)]}
    )

    return result["messages"][-1].content

supervisor = create_agent(
    model=llm,
    tools=[calculation_worker, api_worker],
    system_prompt="""
    You are a supervisor agent.

    Never perform operations yourself.
    Delegate mathematics to calculation_worker.
    Delegate external information to api_worker.

    For independent tasks, request both workers
    together in the same tool-calling response.

    Wait for their results and combine them.
    """
)

result = supervisor.invoke(
    {"messages": [
        HumanMessage(
            content="Multiply 10 by 3 and get the temperature of Bangalore"
        )
    ]}
)

print(result["messages"][-1].content)