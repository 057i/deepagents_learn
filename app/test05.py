# 当前deepagents版本中不支持subagent创建subagent
# 实验层级强制委派


import os
from deepagents import create_deep_agent
from dotenv import load_dotenv, find_dotenv

from app.llm import llm
from app.utils.format_stream_chunk import format_stream_chunk

load_dotenv(find_dotenv())

# 程序员
coder_agent = {
    "name": "coder_agent",
    "description": "程序员，擅长编写代码，帮助用户编写代码",  # description是给主智能体看的
    "system_prompt": "你是一个程序员，擅长编写代码，帮助用户编写代码",  # 是给模型看的
    "tools": []
}

# CTO
cto_agent = {
    "name": "cto_agent",
    "description": "技术总监，负责将战略需求转化为技术任务并分配给工程师。指挥Coder写代码的！",
    # 关键修改：明确告诉 CTO 不要自己写代码，必须找 Coder
    "system_prompt": """你是技术总监。
    注意：你没有编写代码的权限！
    你的职责是：
    1. 分析 CEO 的需求。
    2. 设计技术方案。
    3. 调用 'Coder' 子代理来完成具体的代码编写工作。
    4.如果不能调用Coder,那也不能自己写，直接告诉Ceo做不了
    """,
    "tools": [],
    "subagents": [coder_agent]  # 没有这个属性，硬写的！ dict 底层不识别
}

ceo_agent = create_deep_agent(
    # name="CEO",
    model=llm,
    subagents=[cto_agent],
    tools=[],
    system_prompt="""你是CEO，负责公司战略决策。
   注意：你严禁直接编写代码或操作文件！
   你必须将所有技术相关的开发任务委派给 'CTO' 处理。
   你的工作是验收 CTO 提交的结果。
   """,
)

stream = ceo_agent.stream({
    "messages": [
        ("user", "帮我开发一个贪吃蛇游戏，要求用Python实现,直接提供代码的字符串即可！！")
    ]
})

for chunk in stream:
    for key, value in chunk.items():
        print(format_stream_chunk(key, value))

# 结果是虽然ceo让cto分析需求给coder写，但是因为子智能体不能创建子智能体
# 所以cto自己写了
