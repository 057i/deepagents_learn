import os
from pathlib import Path
from unittest import result

from deepagents import create_deep_agent
from deepagents.backends import FilesystemBackend
from dotenv import load_dotenv, find_dotenv

from app.llm import llm

load_dotenv(find_dotenv())

# 使用filesystemBackend实现长期记忆，跨会话跨线程实现数据共享，长期记忆保存的是结果


workspace_dir = Path("../agent_workspace").resolve()  # 把绝对路径转为相对路径

# 如果路径不存在，则创建
if not workspace_dir.exists():
    os.mkdir(workspace_dir)

# 如果不加virtual_mode，会在其他期房创建文件
file_system_backend = FilesystemBackend(root_dir=workspace_dir, virtual_mode=True)

main_agent = create_deep_agent(
    model=llm,
    backend=file_system_backend,  # 指定长期记忆
    system_prompt="""
    你是一个智能助手，可以使用文件工具进行文件操作和读写！但是只有在用户明确要求的情况下，你才可以创建文件！！
    """,
    tools=[],
)

# 测试不明确
print("测试不明确创建文件")
result1 = main_agent.invoke({
    "messages": [("user", "帮我查询python语言的介绍")]
})
print(result1["messages"][-1].content)

print("测试明确创建文件")
result2 = main_agent.invoke({
    "messages": [("user", "请创建一个文件，并写入javascript语言介绍")]
})
print(result2["messages"][-1].content)
