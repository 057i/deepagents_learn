import os

from deepagents import create_deep_agent
from dotenv import load_dotenv, find_dotenv
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from app.llm import llm

"""
 实验审批机制即人机交互  必须长期记忆/短期记忆+interrupt_on{key:bool|"allow_decisions":[]}
 审批的三种状态 approve通过/edit编辑后通过/reject拒绝
"""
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
        "delete_database": True,
        "delete_file": {"allowed_decisions": ["edit", "reject"]},
        "select_database": False
    }
)

# 第一次invoke/stream不会真的执行，会先判断这次执行需不需要人工确认，如果存在的话要设置完二次执行，第二次才是真的执行
result1 = main_agent.invoke({
    "messages": [("user", "先查询product表的数据！再删除user表，最后，aaa.txt文件")]
}, config=thread_conf)
print(result1)

# interrupt就是需要人机交互的地方,是一个列表，取第0项
interrupt = result1.get("__interrupt__")
print(interrupt)
# [Interrupt(value={'action_requests': [{'name': 'select_database', 'args': {'table_name': 'product'}, 'description': "Tool execution requires approval\n\nTool: select_database\nArgs: {'table_name': 'product'}"}, {'name': 'delete_file', 'args': {'file_path': 'aaa.txt'}, 'description': "Tool execution requires approval\n\nTool: delete_file\nArgs: {'file_path': 'aaa.txt'}"}], 'review_configs': [{'action_name': 'select_database', 'allowed_decisions': ['approve', 'edit', 'reject', 'respond']}, {'action_name': 'delete_file', 'allowed_decisions': ['edit', 'reject']}]}, id='3c76cac42a2571e1673da92fc9e40b0d')]

# action_requests存储的是本次触发的工具及参数, review_configs存储的是后续工具拦截的动作有哪些
"""
[ -> 列表
  Interrupt -> 对象 
     (value  ->  value 属性
          存储拦截信息 -> 字典 {
               'action_requests': -> 列表，存储了本次触发的拦截的工具信息（名字和参数） [
                                  {'name': 'delete_database', 'args': {'table_name': 'user'}, 'description': "To"}, 
                                  {'name': 'delete_file', 'args': {'file_name': 'zhaoweifeng.txt'}, 'description': "T}"}], 
              'review_configs': [ -> 触发拦截工具以后，拦截工具有的后续动作有哪些？
                                 {'action_name': 'delete_database', 'allowed_decisions': ['approve', 'edit', 'reject']}, 
                                 {'action_name': 'delete_file', 'allowed_decisions': ['approve', 'edit', 'reject']}]}, id='efc9a550c63c45bfdb429bf79f6215a6')]
"""

if interrupt and isinstance(interrupt, list):
    for batch_interrupt in interrupt:
        action_requests = batch_interrupt.value.get("action_requests")
        review_configs = batch_interrupt.value.get("review_configs")
        decisions = []  # decisions按照interrupt_on中配置的顺序来存储

        for action_request_item in action_requests:
            action_name = action_request_item.get("name")
            action_args = action_request_item.get("args")

            if action_name == "delete_database":
                decisions.append({
                    "type": "edit",
                    # 修改完参数继续同意
                    "edited_action": {
                        "name": action_name,
                        "args": {
                            "table_name": "user"
                        }
                    }
                })
            elif action_name == "delete_file":
                decisions.append({
                    "type": "reject",
                })

result2 = main_agent.invoke(Command(resume={"decisions": decisions}), config=thread_conf)
print(f"最终结果{result2["messages"][-1].content}")
