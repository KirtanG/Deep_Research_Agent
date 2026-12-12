import json
import logging
import re
from collections.abc import Generator
from typing import Any

from langchain.chat_models import init_chat_model
from langchain_classic.output_parsers import OutputFixingParser
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable
from pydantic import BaseModel, ValidationError

from app.agent.prompts import query_writer_instructions
from app.agent.schemas import SearchQueryList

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

def build_chain[T:BaseModel](model, schema: type[T], system_prompt: str, add_format_instructions: bool = True, max_retries: int = 3, template_vars: dict | None = None) -> tuple[Runnable,Runnable]:
        parser = TolerantParser(pydantic_object=schema)
        fixing = OutputFixingParser.from_llm(parser=parser, llm=model, max_retries=max_retries)

        if add_format_instructions and "{format_instructions}" not in system_prompt:
            system_prompt = f"{system_prompt}\n\n{{format_instructions}}"

        partials: dict = dict(template_vars or {})
        if "{format_instructions}" in system_prompt:
            partials["format_instructions"] = parser.get_format_instructions()

        prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt)
        ])
        if partials:
            prompt = prompt.partial(**partials)   # runs for template vars regardless of add_format_instructions

        return prompt | model | fixing , prompt

model = init_chat_model(
        model = "nvidia:nvidia/nemotron-3.5-lightning-30b-a3b",
        temperature = 1.0,
        api_key = "nvapi-"
    )

chain, prompt = build_chain(model=model, schema=SearchQueryList, system_prompt=query_writer_instructions,add_format_instructions=False,template_vars={
            "current_date":"06-12-2026",
            "number_queries":3,
            "research_topic":"hi lol"
        })

rendered = prompt.invoke({})
print(rendered.to_string())

# Or print message-by-message:
for msg in rendered.messages:
    msg.pretty_print()