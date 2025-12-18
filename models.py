from pydantic import BaseModel
from typing import List

# Request format for /recommend
class RecommendRequest(BaseModel):
    query: str

#assessment object structure
class Assessment(BaseModel):
    url: str
    name: str
    adaptive_support: str
    description: str
    duration: int
    remote_support: str
    test_type: List[str]

# Full response format for /recommend
class RecommendResponse(BaseModel):
    recommended_assessments: List[Assessment]