import os

from dotenv import load_dotenv, find_dotenv
from deepagents import create_deep_agent
from langchain.agents.middleware import ModelCallLimitMiddleware, ToolCallLimitMiddleware
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

from app.llm import llm

# 测试中间件
# SummarizationMiddleware 压缩历史上下文记录，适用于较长的上下文时候
# ModelCallLimitMiddleware  模型调用次数限制


load_dotenv(find_dotenv())


@tool
def delete_database(table_name: str):
    """
    高危动作工具，删除传入的表名的数据库表
    :param table_name: 要删除的表名
    :return: 操作返回的结果
    """

    print(f"调用工具delete_database，删除了{table_name}表")
    return f"删除{table_name}表成功"


@tool
def delete_file(file_path: str):
    """
    高危动作工具，删除传入的文件路径的文件
    :param file_path: 要删除的文件路径
    :return: 操作返回的结果
    """

    print(f"调用工具delete_file，删除了{file_path}文件")
    return f"删除{file_path}文件成功"


@tool
def select_database(table_name: str):
    """
    查询数据库表
    :param table_name: 要查询的表名
    :return: 查询结果
    """
    print(f"调用工具select_database，查询了{table_name}表")
    return f"查询{table_name}表成功"


# 设置记忆+线程id才能在人机交互的打断后恢复记忆
checkpointer = InMemorySaver()
thread_conf = {
    "configurable": {
        "thread_id": "hhhhh"
    }
}

main_agent = create_deep_agent(
    model=llm,
    tools=[delete_database, delete_file, select_database],
    system_prompt="""
    回答使用中文，调用对应的工具实现对应的功能！
    """,
    checkpointer=checkpointer,
    # 需要人工确认的工具
    interrupt_on={
        "delete_database": False,
        "delete_file": False,
        "select_database": False
    },
    #
    middleware=[
        # deepagents内部默认包含了一个SummarizationMiddleware，用于压缩历史上下文记录，适用于较长的上下文时候
        # SummarizationMiddleware(model=llm,
        #                         backend=StoreBackend(store=InMemoryStore(), namespace=lambda ctx: ("logs",))),
        # 模型调用次数限制
        # ModelCallLimitMiddleware(
        #     thread_limit=1,# 同一个线程id的总调用次数限制
        #     run_limit=1, # 一次执行会话内的总调用次数限制
        #     exit_behavior="error"# 达到条件的行为限制  end -> 结束   | error -> 抛出异常 [error - try]
        # ),

        # 同上，只是多了一个tool_name参数为工具名称
        ToolCallLimitMiddleware(tool_name="delete_database",
                                thread_limit=1,
                                run_limit=1,
                                exit_behavior="error")
    ]
)

result = main_agent.invoke({
    "messages": [("user", "先删除product表的数据！再删除user表，最后查询aaa.txt文件")]
}, config=thread_conf)
print(result)
