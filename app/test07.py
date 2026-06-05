import os
from typing import TypedDict, Annotated

from deepagents import CompiledSubAgent, create_deep_agent
from dotenv import load_dotenv, find_dotenv
from langgraph.graph import add_messages, StateGraph, END

from app.llm import llm

load_dotenv(find_dotenv())


# 图版本子智能体，最少保留一个messages用来存储节点之间数据共享
class SubState(TypedDict):
    # 固定格式
    messages: Annotated[list, add_messages]
    name: str


def process_node(state: SubState):
    print(f"调用了graph子节点，传入参数为{state}")

    return {
        "messages": [("ai", f"进过子节点处理完的结果，元数据内容为{state["messages"][-1].content}")]
    }


work_flow = StateGraph(SubState)
work_flow.add_node(
    "worker", process_node
)

work_flow.set_entry_point("worker")
work_flow.add_edge("worker", END)
compiled_graph = work_flow.compile()

sub_agent = CompiledSubAgent(
    name="graph_subagent",
    description="处理所有的业务逻辑！！",
    runnable=compiled_graph,
)

main_agent = create_deep_agent(
    model=llm,
    subagents=[sub_agent],
    tools=[],
    system_prompt="""
   你是一个指挥官，所有的业务动作，都需要使用graph_subagent进行处理！
    """,
)

# 传入input是简单传入，单轮对话
# messages传入，是多轮对话
for chunk in main_agent.stream({
    "input": "处理一段复杂业务，并核对id=1用户的数据是什么？"
}):
    print(chunk)
