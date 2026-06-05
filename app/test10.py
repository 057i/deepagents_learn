import os

from deepagents import create_deep_agent
from deepagents.backends import StoreBackend
from dotenv import load_dotenv, find_dotenv
from langgraph.store.memory import InMemoryStore

from app.llm import llm

# 测试storebackend存储，如果是生产环境，尽量用类似radis_store ,store跨进程跨线程实现数据共享

store = InMemoryStore()

main_agent = create_deep_agent(
    model=llm,
    system_prompt="""
      你要把用户的重要信息保存到user_profile.txt文件中！
      获取用户信息可以读取user_profile.txt文件！
    """,
    tools=[],
    # 如果要定义store存储，那就要先定义backend
    # 0.7版本之前的
    # store=store,
    # backend=StoreBackend()
    # 0.7版本之后的新版本backend
    backend=StoreBackend(store=store,
                         namespace=lambda ctx: ("logs",)
                         )
)

config_a = {
    "configurable": {
        "thread_id": "a"
    }
}

config_b = {
    "configurable": {
        "thread_id": "b"
    }
}

result_a = main_agent.invoke({
    "messages": [
        ("user", "我是aaaaa,我今年60了")
    ]
}, config=config_a)

print(result_a["messages"][-1].content)

# 必须写成(logs,)  要加逗号，不然变字符串
# key必须加/，不然找不到
print(store.get(("logs",), "/user_profile.txt"))

# print(store.search(("logs",)))
result_b = main_agent.invoke({
    "messages": [
        ("user", "我是谁，我多大了")
    ]
}, config=config_b)
print(result_b["messages"][-1].content)
