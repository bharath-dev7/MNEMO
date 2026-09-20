"""
Schemas for Benchmark V2.
Supports extended attributes for complex mutation chains, confidence levels, and temporal intervals.
"""

from enum import Enum
from typing import List, Optional
from pydantic import BaseModel, Field

class ScenarioV2(str, Enum):
    S1_STABLE = "S1_STABLE"
    S2_TEMPORAL = "S2_TEMPORAL"
    S3_UPDATE = "S3_UPDATE"
    S4_CONFLICT = "S4_CONFLICT"
    S5_MULTIHOP = "S5_MULTIHOP"
    S6_NOISE = "S6_NOISE"

class MemoryCategoryV2(str, Enum):
    STABLE = "STABLE"
    TEMPORAL = "TEMPORAL"
    UPDATE = "UPDATE"
    CONFLICT = "CONFLICT"
    MULTIHOP = "MULTIHOP"
    NOISE = "NOISE"

class MemoryRecordV2(BaseModel):
    id: str = Field(..., description="Unique memory identifier, e.g., mem_v2_0001")
    session_id: int = Field(..., description="Simulated conversation session index (1..N)")
    timestamp: str = Field(..., description="ISO-8601 timestamp")
    content: str = Field(..., description="Conversational utterance or memory statement")
    category: MemoryCategoryV2 = Field(..., description="Benchmark scenario category")
    fact_key: str = Field(..., description="Entity or topic key, e.g., user_primary_os")
    is_active: bool = Field(True, description="True if currently active and true")
    supersedes_id: Optional[str] = Field(None, description="Previous memory ID superseded by this record")
    expires_at: Optional[str] = Field(None, description="ISO-8601 expiration time for ephemeral records")
    conflicts_with_id: Optional[str] = Field(None, description="ID of contradictory memory if part of a conflict pair")
    confidence: float = Field(1.0, description="Assertion confidence score (0.0 to 1.0)")
    valid_from: Optional[str] = Field(None, description="Start time of validity window")
    valid_until: Optional[str] = Field(None, description="End time of validity window")

class GroundTruthProbeV2(BaseModel):
    probe_id: str = Field(..., description="Unique probe identifier, e.g., probe_v2_001")
    scenario: ScenarioV2 = Field(..., description="Target scenario")
    question: str = Field(..., description="Question submitted to the conversational agent")
    expected_memory_ids: List[str] = Field(default_factory=list, description="IDs of ground-truth memories needed to answer")
    outdated_memory_ids: List[str] = Field(default_factory=list, description="IDs of superseded/expired memories that should NOT be retrieved")
    noise_memory_ids: List[str] = Field(default_factory=list, description="IDs of distracting noise memories")
    conflicting_pair_ids: List[List[str]] = Field(default_factory=list, description="Pairs of IDs that contradict each other")
    ground_truth_answer: str = Field(..., description="Canonical reference answer")
    required_keywords: List[str] = Field(default_factory=list, description="Keywords that MUST be in the generated answer")
    forbidden_keywords: List[str] = Field(default_factory=list, description="Keywords that must NOT appear in the answer")
    is_paraphrased: bool = Field(False, description="True if probe uses semantic paraphrasing without verbatim keywords")
    temporal_scope: str = Field("CURRENT", description="CURRENT or HISTORICAL")
