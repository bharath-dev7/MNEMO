"""
Pydantic schemas for Memory Records and Ground Truth Probes.
"""

from pydantic import BaseModel, Field
from typing import List, Optional
from enum import Enum

class ScenarioEnum(str, Enum):
    S1_STABLE = "S1_STABLE"
    S2_TEMPORAL = "S2_TEMPORAL"
    S3_UPDATE = "S3_UPDATE"
    S4_CONFLICT = "S4_CONFLICT"
    S5_MULTIHOP = "S5_MULTIHOP"
    S6_NOISE = "S6_NOISE"

class MemoryCategory(str, Enum):
    STABLE = "STABLE"
    TEMPORAL = "TEMPORAL"
    UPDATE = "UPDATE"
    CONFLICT = "CONFLICT"
    MULTIHOP = "MULTIHOP"
    NOISE = "NOISE"

class MemoryRecord(BaseModel):
    id: str = Field(..., description="Unique identifier, e.g., mem_001")
    session_id: int = Field(..., description="Simulated conversation session index (1..N)")
    timestamp: str = Field(..., description="ISO-8601 timestamp")
    content: str = Field(..., description="Raw conversational utterance or memory content")
    category: MemoryCategory = Field(..., description="Information scenario category")
    fact_key: str = Field(..., description="Entity or topic key, e.g. user_operating_system")
    is_active: bool = Field(True, description="True if valid and current; False if superseded or expired")
    supersedes_id: Optional[str] = Field(None, description="ID of the previous memory this record invalidates")
    expires_at: Optional[str] = Field(None, description="Expiration timestamp for ephemeral facts")
    conflicts_with_id: Optional[str] = Field(None, description="ID of contradictory memory if part of a conflict pair")

class GroundTruthProbe(BaseModel):
    probe_id: str = Field(..., description="Unique probe identifier, e.g. probe_001")
    scenario: ScenarioEnum = Field(..., description="Target benchmark scenario")
    question: str = Field(..., description="User question submitted to the conversational agent")
    expected_memory_ids: List[str] = Field(default_factory=list, description="IDs of ground-truth relevant memories")
    outdated_memory_ids: List[str] = Field(default_factory=list, description="IDs of superseded/expired memories that should NOT be retrieved")
    noise_memory_ids: List[str] = Field(default_factory=list, description="IDs of distracting chitchat records")
    conflicting_pair_ids: List[List[str]] = Field(default_factory=list, description="Pairs of IDs that contradict each other")
    ground_truth_answer: str = Field(..., description="Canonical correct answer")
    required_keywords: List[str] = Field(default_factory=list, description="Keywords that MUST be present in a correct answer")
    forbidden_keywords: List[str] = Field(default_factory=list, description="Keywords that must NOT be asserted as true (e.g. outdated facts)")
