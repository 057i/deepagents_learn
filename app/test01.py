"""
使用tavily search+deepagents写一个网络搜索查询查询

"""
from deepagents import create_deep_agent
from dotenv import load_dotenv, find_dotenv
import os

from langchain_core.tools import tool
from tavily import TavilyClient

from app.llm import llm

# find_dotenv()会自动寻找当前目录及父目录下的.env文件，并返回其路径
load_dotenv(find_dotenv())

tavily_client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))


@tool
def internet_search(query: str,  # 查询内容
                    max_resulty: int = 5,  # 最大返回结果数量
                    include_raw_content: bool = False  # 是否展示全部内容
                    ):
    """
        互联网搜索工具
        Args:
            query: 搜索查询内容
            max_resulty: 最大返回结果数量
            include_raw_content: 是否精简搜索结果，默认为False，如果为True则返回原始搜索结果，否则返回精简后的结果
    """

    result = tavily_client.search(query=query, max_resulty=max_resulty, include_raw_content=include_raw_content)

    return result


deep_agent = create_deep_agent(
    model=llm,
    tools=[internet_search],
    subagents=[],
    system_prompt="""
你是一个互联网搜索专家，擅长使用互联网搜索工具来获取信息。请根据用户的查询内容，使用互联网搜索工具来获取相关信息，并将结果返回给用户。
""")

result = deep_agent.invoke({
    "messages": [
        ("user", "查询人工智能和机器人的热门新闻信息！")
    ]
})

print(result)

print(result["messages"][-1].content)  # 最后一条就是渲染的结果
