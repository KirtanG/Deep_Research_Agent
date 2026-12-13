import asyncio

from langchain.messages import HumanMessage
from langchain_core.runnables import RunnableConfig

from app.agent.graph import graph
from app.agent.state import OverallState


async def main():
    state: OverallState = {
        "messages": [HumanMessage(content="How to use PyTorch with TPU on Google Colab?")],
        "search_query": [],
        "web_research_result": [],
        "sources_gathered": [],
        "initial_search_query_count": 3,
        "max_research_loops": 3,
        "research_loop_count": 0,
        "reasoning_model": "gemini-3-flash",
    }

    # 2. Prepare configuration
    config: RunnableConfig = {
        "configurable": {
            "query_generator_model":"nvidia:nvidia/nemotron-3.5-super-vl-120b-a12b",
            "reflection_model":"nvidia:nvidia/nemotron-3-ultra-550b-a55b",
            "answer_model":"nvidia:minimaxai/minimax-m3.1-flash",
            "number_of_pages":5,
            "max_research_loops":3,
            "number_of_initial_queries": 3,
        }
    }

    result = await graph.ainvoke(state,config)
    messages = result.get("messages", [])
    if messages:
        print(messages[-1].content)



if __name__ == "__main__":
    asyncio.run(main())