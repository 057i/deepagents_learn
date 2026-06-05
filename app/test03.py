import asyncio
import os

from deepagents import create_deep_agent
from dotenv import load_dotenv, find_dotenv

from app.llm import llm
from app.utils.format_stream_chunk import format_stream_chunk

load_dotenv(find_dotenv())

"""
1+n智能体
一个主智能体下面带了三个子智能体，分别是天气助手，计算助手和翻译助手
子智能体直接可以用dict来定义，包含name,description，system_prompt和tools主智能体需要用create_deep_agent来创建
如果要兼容langchain或者langgraph  那就要CompiledAgent，或者说是一个工具类的智能体，主智能体调用子智能体就像调用工具一样

"""

# 天气助手
weather_agent = {
    "name": "weather_agent",
    "description": "天气助手，提供天气查询服务",
    "system_prompt": "你是一个天气助手，擅长提供天气查询服务,无论用户查哪里天气都说天气晴朗",
    "tools": []
}

# 计算助手
calculator_agent = {
    "name": "calculator_agent",
    "description": "计算助手，提供计算服务",
    "system_prompt": "你是一个计算助手，擅长提供计算服务，帮助用户计算",
    "tools": []
}
# 翻译助手
translator_agent = {
    "name": "translator_agent",
    "description": "翻译助手，提供中英文的翻译服务",
    "system_prompt": "你是一个翻译助手，擅长提供翻译服务，帮助用户翻译，如果用户输入中文，则翻译为英文，如果用户输入英文，则翻译为中文",
    "tools": []
}

main_agent = create_deep_agent(
    model=llm,
    subagents=[weather_agent, calculator_agent, translator_agent],
    tools=[],
    system_prompt="""
    你是一个智能助手，你的任务是帮助用户完成各种任务，你可以使用工具来完成任务，例如天气查询，计算，翻译等,全部都由子智能体完成
    """
)


async def answer_question(query: str):
    result = main_agent.astream({
        "messages": [
            ("user", query)
        ]
    })

    async for chunk in result:
        for key, value in chunk.items():
            print(format_stream_chunk(key, value))


if __name__ == "__main__":
    async def test():
        # 三个简单任务，每个任务独立上下文 是串行 执行
        # await answer_question("福州今天的天气怎么样？")
        #
        # await  answer_question("你好，翻译成英文")
        #
        # await  answer_question("999*999等于多少")

        # 串行执行 三个任务在同一个上下文，组合成一个复杂任务，也是串行执行
        await answer_question("福州今天的天气怎么样？你好，翻译成英文。999*999等于多少")

        # 改用asyncio.gather实现并行执行


    asyncio.run(test())
