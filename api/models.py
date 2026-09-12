from typing import Optional

from pydantic import BaseModel, Field

from agent.schemas import StructuredResponse


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1)
    thread_id: str = Field(default="default-thread")


class AskResponse(StructuredResponse):
    pass


class AddDocumentRequest(BaseModel):
    doc_id: str = Field(..., min_length=1)
    title: str = Field(default="")
    body: str = Field(..., min_length=1)


class AddDocumentResponse(BaseModel):
    status: str
    doc_id: str
    chunks_indexed: dict


class ErrorResponse(BaseModel):
    error: str
    detail: Optional[str] = None
