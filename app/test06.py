import os
from deepagents import CompiledSubAgent, create_deep_agent
from dotenv import load_dotenv, find_dotenv
from langchain.agents import create_agent
from langchain_core.tools import tool
from app.llm import llm

# deepagent使用CompiledSubAgent兼容langchain版本子智能体create_agent

load_dotenv(find_dotenv())


@tool
def query_weather(city: str):
    """查询天气工具"""
    return f"{city}是晴天，温度25"


subagent = create_agent(
    model=llm,
    tools=[query_weather],
)

# 兼容langchain的agent
compiled_subagent = CompiledSubAgent(
    name="subagent",
    description="子智能体，可以使用天气查询查天气",
    runnable=subagent,
)

main_agent = create_deep_agent(
    model=llm,
    subagents=[compiled_subagent],
    tools=[],
    system_prompt="""
    你是一个智能助手，你的任务是帮助用户完成各种任务，你可以使用工具来完成任务，例如天气查询，计算，翻译等,全部都由子智能体完成
    """,
)

result = main_agent.invoke({
    "messages": [
        ("user", "福州今天的天气怎么样？")
    ]
})

print(result["messages"][-1].content)
