import os
from pathlib import Path

from deepagents import create_deep_agent
from deepagents.backends import FilesystemBackend
from dotenv import load_dotenv, find_dotenv

from app.llm import llm

"""测试skill，skill是模型思考方式，不会像配置tools一样有单独的调用"""
current_dir = Path(__file__).resolve()
file_backend = FilesystemBackend(root_dir=current_dir, virtual_mode=True)

main_agent = create_deep_agent(
    model=llm,
    backend=file_backend,
    system_prompt="""
    你是一个智能助手，可以使用SKILL技能！
    """,
    tools=[],
    skills=["skills"],  # 相对于filesystembackend文件夹下的skills文件夹
)

query = "我早上起床晚了，赶公交车差点摔倒，还好最后到了公司,用emoji表情表示"
result = main_agent.invoke(
    {
        "messages": [
            ("user", query)
        ]
    }
)
print(f"结果：{result}")

print(f"最终输出结果：{result['messages'][-1].content}")
# 最终输出结果：😴⏰🚍😨💨🏃‍♂️🚧😅💼