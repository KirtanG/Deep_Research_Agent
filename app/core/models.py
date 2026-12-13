from pydantic import BaseModel


class ResearchRequest(BaseModel):
    question: str
    initial_search_query_count: int = 3
    max_research_loops: int = 2
    reasoning_model: str = ""
    thread_id: str | None = None