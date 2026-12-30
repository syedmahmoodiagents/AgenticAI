import requests
from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage, ToolMessage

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

    result1 = calculation_agent.invoke(
        {"messages": [HumanMessage(content=question)]}
    )

    # for message in result1["messages"]:
    #     if isinstance(message, ToolMessage):
    #         print(message.name, ":", message.content)

    return result1["messages"][-1].content



@tool
def api_worker(question: str) -> str:
    """Delegate weather and external API tasks to the API agent."""

    print("API Agent Invoked:", question)

    result2 = api_agent.invoke(
        {"messages": [HumanMessage(content=question)]}
    )

    # for message in result2["messages"]:
    #     if isinstance(message, ToolMessage):
    #         print(message.name, ":", message.content)

    return result2["messages"][-1].content


supervisor = create_agent(
    model=llm,
    tools=[calculation_worker, api_worker],
    system_prompt="""
    You are a task decomposition and delegation agent.

    Identify every independent task in the user question.

    The order of tasks in the question does not matter.

    Delegate mathematics to calculation_worker.
    Delegate temperature and weather to api_worker.

    If both tasks are present, invoke BOTH workers.

    Example 1:
    User: Get temperature of London and multiply 10 by 15.
    Call api_worker for temperature of London.
    Call calculation_worker for multiply 10 by 15.

    Example 2:
    User: Multiply 10 by 15 and get temperature of London.
    Call calculation_worker for multiply 10 by 15.
    Call api_worker for temperature of London.

    Do not finish until every task has been completed.
    Include all worker results in the final answer.
    """
)

result3 = supervisor.invoke(
    {"messages": [
        HumanMessage(
            content="Multiply 20 by 5 get the temperature of Banglore"
        )
    ]}
)

print(result3["messages"][-1].content)

# for message in result3["messages"]:
#     if isinstance(message, ToolMessage):
#         print(message.name, ":", message.content)


