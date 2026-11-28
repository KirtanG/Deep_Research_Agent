import json
import logging
import re
from collections.abc import Generator
from typing import Any

from langchain_classic.output_parsers import OutputFixingParser
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, ValidationError

logger = logging.getLogger(__name__)

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_decoder = json.JSONDecoder()

def json_candidates(text: str) -> Generator[Any, Any, None]: 
    # Custom: survives <think> blocks, prose, and code fences
    text = _THINK_RE.sub("", text)
    i = 0
    while i < len(text):
        if text[i] in "{[":
            try:
                obj, end = _decoder.raw_decode(text, i)
            except json.JSONDecodeError:
                i += 1
                continue
            yield obj
            i: int = end
        else:
            i += 1

class TolerantParser[T:BaseModel](PydanticOutputParser[T]):
    """Replaces parse_json_model: raise OutputParserException so OutputFixingParser triggers."""

    def parse(self, text: str) -> T:
        first_error = None
        for candidate in json_candidates(text):
            try:
                return self.pydantic_object.model_validate(candidate)
            except ValidationError as exc:
                first_error = first_error or "; ".join(
                    f"{'.'.join(str(p) for p in e['loc']) or '(root)'}: {e['msg']}"
                    for e in exc.errors()[:5]
                )
        raise OutputParserException(first_error or "no valid JSON object found in the reply")
    
def build_chain[T:BaseModel](model, schema: type[T], max_retries: int = 3):
    parser = TolerantParser(pydantic_object=schema)  # replaces format_instructions()
    fixing = OutputFixingParser.from_llm(  # replaces the ainvoke_json retry loop
        parser=parser,
        llm=model,
        max_retries=max_retries,
    )
    prompt = ChatPromptTemplate.from_messages([
        ("system", "{task}\n{format_instructions}"),
        ("user", "{input}"),
    ]).partial(format_instructions=parser.get_format_instructions())
    return prompt | model | fixing



