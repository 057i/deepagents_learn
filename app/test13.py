import os
import time

from deepagents import create_deep_agent
from dotenv import load_dotenv, find_dotenv
from langchain.agents.middleware import wrap_tool_call
from langchain_core.tools import tool

from app.llm import llm

load_dotenv(find_dotenv())


# 测试自定义中间件


@tool
def add_number(a: int, b: int):
    """计算两个数相加"""
    time.sleep(0.5)
    result = a + b
    print(f"调用工具add_number，结果为{result}")
    return result


@wrap_tool_call
def log_tool_call(request, handler):
    """
    中间件，监控工具调用，进行前后日志的输出，但是最后要把handler(request)传回去
    :param request:  调用目标工具的参数
    :param handler:  执行目标工具的执行器
    :return:  最终返回结果
    """

    print("===========进入了中间件===============")
    print(f"request={request}")

    print(f"handler={handler}")

    # 前置增强逻辑写这里,就是传入参数更改

    result = handler(request)

    # 后置增强逻辑写这里,就是返回结果更改

    print(f"result={result}")
    print("========退出中间件============")

    return result


deep_agent = create_deep_agent(
    model=llm,
    tools=[add_number],
    system_prompt="""
    你是一个计算器助手，使用add_numbers工具完成加法计算，回答仅返回计算结果。
    """,
    middleware=[log_tool_call]

)

result = deep_agent.invoke({
    "messages": [("user", "请计算998*998")],
})

print("======最终回复======")
print(result["messages"][-1].content)
