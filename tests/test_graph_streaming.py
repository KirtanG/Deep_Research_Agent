import asyncio

from langchain.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage
from langchain_core.messages import AIMessageChunk
from langchain_core.runnables import RunnableConfig

from app.agent.graph import graph
from app.agent.state import OverallState


def _render_message_chunk(token: AIMessageChunk) -> None:
    if token.text:
        print(token.text, end="|")
    if token.tool_call_chunks:
        print(token.tool_call_chunks)
    # N.B. all content is available through token.content_blocks


def _render_completed_message(message: AnyMessage) -> None:
    if isinstance(message, AIMessage) and message.tool_calls:
        print(f"Tool calls: {message.tool_calls}")
    if isinstance(message, ToolMessage):
        print(f"Tool response: {message.content_blocks}")

async def main():
    state: OverallState = {
        "messages": [HumanMessage(content="How to use PyTorch with TPU on Google Colab?")],
        "search_query": [],
        "web_research_result": [],
        "sources_gathered": [],
        "initial_search_query_count": 3,
        "max_research_loops": 3,
        "research_loop_count": 0,
        "reasoning_model": "gemini-2.5-flash",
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

    async for chunk in graph.astream(
        input = state,
        config = config,
        stream_mode=["updates","messages"],
        version="v2"
    ):
        if chunk["type"] == "messages":
            token, metadata = chunk["data"]
            #print(f"\nMessages Metadata:\n{metadata}\n")                         
            if metadata['langgraph_node'] == "finalize_answer" and isinstance(token, AIMessageChunk):
                _render_message_chunk(token)
        elif chunk["type"] == "updates":

            for source, update in chunk["data"].items():
                if source == "generate_query":
                    print("\n Generated Queries:\n") 
                    for query in update['search_query']:
                        print(query)
                elif source == "web_research":
                    print("\nSearching the internet\n")
                elif source == "reflection":
                    print("\nVerifying\n")
                if source in ("model", "tools"):  # `source` captures node name
                    _render_completed_message(update["messages"][-1])




if __name__ == "__main__":
    asyncio.run(main())