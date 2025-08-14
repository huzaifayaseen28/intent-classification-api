from pydantic import BaseModel
from typing import List

class Query(BaseModel):
    text: str

class BatchQuery(BaseModel):
    texts: List[str]
