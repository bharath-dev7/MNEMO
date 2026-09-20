"""
Data Models for LOCMEM V1.
Defines core memory records, state enums, gate decisions, query classifications, and provenance.
"""

from enum import Enum
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field

class MemoryType(str, Enum):
    STABLE_FACT = "STABLE_FACT"
    PREFERENCE = "PREFERENCE"
    TEMPORAL_FACT = "TEMPORAL_FACT"
    EVENT = "EVENT"
    RELATIONSHIP = "RELATIONSHIP"

class MemoryStatus(str, Enum):
    ACTIVE = "ACTIVE"
    SUPERSEDED = "SUPERSEDED"
    EXPIRED = "EXPIRED"
    ARCHIVED = "ARCHIVED"
    CONFLICTED = "CONFLICTED"

class GateAction(str, Enum):
    KEEP = "KEEP"
    DISCARD = "DISCARD"
    TEMPORARY = "TEMPORARY"

class QueryType(str, Enum):
    CURRENT = "CURRENT"
    HISTORICAL = "HISTORICAL"
    PREFERENCE = "PREFERENCE"
    FACT = "FACT"
    RELATIONSHIP = "RELATIONSHIP"
    OPEN_ENDED = "OPEN_ENDED"
    NO_MEMORY_REQUIRED = "NO_MEMORY_REQUIRED"

class GateDecision(BaseModel):
    decision: GateAction
    reason: str
    importance: float = Field(0.5, ge=0.0, le=1.0)
    confidence: float = Field(0.5, ge=0.0, le=1.0)
    memory_type: MemoryType = MemoryType.STABLE_FACT

class MemoryRecordV1(BaseModel):
    id: str = Field(..., description="Unique identifier for the memory record")
    content: str = Field(..., description="Normalized memory content text")
    memory_type: MemoryType = Field(MemoryType.STABLE_FACT, description="Classified memory type")
    source: str = Field("conversation", description="Origin source of the memory")
    created_at: str = Field(..., description="ISO-8601 creation timestamp")
    valid_from: Optional[str] = Field(None, description="ISO-8601 start of temporal validity")
    valid_until: Optional[str] = Field(None, description="ISO-8601 end of temporal validity (expiration)")
    status: MemoryStatus = Field(MemoryStatus.ACTIVE, description="Lifecycle status")
    confidence: float = Field(1.0, ge=0.0, le=1.0, description="Epistemic confidence in this memory")
    importance: float = Field(0.5, ge=0.0, le=1.0, description="Assessed importance weight")
    embedding: Optional[bytes] = Field(None, description="Binary serialized embedding vector")
    related_memory_ids: List[str] = Field(default_factory=list, description="IDs of linked or multi-hop memories")
    supersedes: Optional[str] = Field(None, description="ID of memory this record invalidates/replaces")
    superseded_by: Optional[str] = Field(None, description="ID of memory that replaced this record")
    conflicts_with: List[str] = Field(default_factory=list, description="IDs of contradictory memories")
    fact_key: Optional[str] = Field(None, description="Entity or topic key for exact correlation")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Arbitrary inspectable metadata")

    class Config:
        use_enum_values = True

class RetrievalProvenance(BaseModel):
    query: str
    memory_id: str
    similarity_score: float
    final_score: float
    retrieval_rank: int
    reason: str
    breakdown: Dict[str, float] = Field(default_factory=dict)

class RetrievalResult(BaseModel):
    query: str
    query_type: QueryType
    memories: List[MemoryRecordV1]
    provenance: List[RetrievalProvenance]
    is_no_memory_required: bool = False
    latency_ms: float = 0.0
