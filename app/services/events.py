import json
from collections.abc import AsyncGenerator
from typing import Any

from fastapi import FastAPI
from langchain_core.messages import AIMessageChunk


async def event_generator(state:dict, config:dict, app: FastAPI) -> AsyncGenerator[str, Any]:
    try:
        async for chunk in app.state.graph.astream(
            input=state,
            config=config,
            stream_mode=["updates", "messages"],
            version="v2",
        ):
            if chunk["type"] == "messages":
                token, metadata = chunk["data"]
                if (
                    metadata.get("langgraph_node") == "finalize_answer"
                    and isinstance(token, AIMessageChunk)
                    and token.text
                ):
                    payload = {"type": "token", "text": token.text}
                    yield f"data: {json.dumps(payload)}\n\n"
            elif chunk["type"] == "updates":
                for source, update in chunk["data"].items():
                    if source == "generate_query":
                        payload = {
                            "type": "status",
                            "node": source,
                            "queries": update.get("search_query", []),
                        }
                    elif source == "web_research":
                        payload = {
                            "type": "status",
                            "node": source,
                            "query": update.get("search_query", []),
                            "sources": update.get("sources_gathered", []),
                        }
                    elif source == "reflection":
                        payload = {
                            "type": "status",
                            "node": source,
                            "loop": update.get("research_loop_count"),
                            "is_sufficient": update.get("is_sufficient"),
                            "knowledge_gap": update.get("knowledge_gap"),
                            "follow_up_queries": update.get("follow_up_queries", []),
                        }
                    else:
                        continue

                    yield f"data: {json.dumps(payload)}\n\n"

        yield f"data: {json.dumps({'type': 'done'})}\n\n"
    except Exception as exc:  # noqa: BLE001
        yield f"data: {json.dumps({'type': 'error', 'error': str(exc)})}\n\n"