from typing import List,Literal,Optional
from typing_extensions import TypedDict
from pydantic import BaseModel,Field
from langchain_core.documents import Document

class RouteDecision(BaseModel):
    route :Literal["kb","direct","web"]=Field(
        description="Use kb for questions needing Agentic RAG documents,direct for greetings/simple chat."
    )
    resolved_query: str = Field(
        description="The user's question rewritten to be fully self-contained, "
                    "with any pronouns or references ('it', 'that', 'which') "
                    "resolved using the conversation history. If the question "
                    "is already self-contained, return it unchanged."
    )

class EvidenceGrade(BaseModel):
    reason:str
    grade:Literal["good","weak"]=Field(
        description="good means evidence can answer the question, weak means not enough evidence."
    )

class AgentState(BaseModel):
    question:str
    current_query:str
    resolved_query:str=""
    kb_docs:List[Document]
    web_sources: list[str] = []
    chat_history:List[dict]=[]
    web_results:str
    kb_grade:str
    web_grade:str
    answer:str
    is_unsafe:bool=False
    unsafe_category:str="None"
    source_used: Literal["", "kb", "web", "direct", "refused", "error","insufficient"] = ""
    retry_count:int=0