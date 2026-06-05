# 组合storeCompsiteBackend
import os
from pathlib import Path

from deepagents import create_deep_agent
from deepagents.backends import FilesystemBackend, CompositeBackend, StoreBackend
from langgraph.store.memory import InMemoryStore

from app.llm import llm

workspace_dir = Path("../agent_workspace").resolve()

if not workspace_dir.exists():
    os.mkdir(workspace_dir)

    # 声明文件系统持久化

store = InMemoryStore()


def create_compsite_backend():
    """
    创建组合backend
    :return:
    """
    filesystem_backend = FilesystemBackend(root_dir=workspace_dir, virtual_mode=True)
    storebackend = StoreBackend(store=store,
                                namespace=lambda ctx: ("logs",))
    return CompositeBackend(
        default=filesystem_backend,
        routes={
            # 通过路由方式转发存储到 store，这里的文件名不管叫什么都是key值，不是真正的文件
            "/store/": storebackend
        }
    )


agent = create_deep_agent(
    model=llm,
    backend=create_compsite_backend(),
    system_prompt="""
    你是一个智能助手。
    - 普通文件：直接写入文件名（如 `report.txt`），保存到本地 workspace。
    - 重要记忆：写入 `/store/` 目录（如 `/store/profile.txt`），保存到store指定的存储方式中。
    """
)

print("测试混合存储")

result = agent.invoke({
    "messages": [
        ("user", "1. 创建本地文件 local.txt，内容'本地文件'。\n"
                 "2. 创建记忆文件 /store/memory.txt，内容'重要记忆'。")
    ]
}, config={
    "configurable": {
        "thread_id": "test_compsite"
    }
})

print(f"ai返回结果{result["messages"][-1].content}")

# 本地验证
print(store.get(("logs",), "/memory.txt"))
