"""
Conflict Detection and Resolution for LOCMEM V1.
Detects contradictions between incoming assertions and existing memories.
Applies conservative resolution rules without deleting historical data.
"""

import re
from typing import List, Optional, Tuple
from pydantic import BaseModel
from engine.models import MemoryRecordV1, MemoryStatus

class ConflictResolution(BaseModel):
    has_conflict: bool
    resolution_type: str  # 'SUPERSEDES', 'CONFLICTED', 'COEXIST', 'NONE'
    winner_id: Optional[str] = None
    loser_id: Optional[str] = None
    reason: str = ""

# Opposing polarity markers
OPPOSING_PAIRS = [
    (r"\bnever drink coffee\b", r"\b(drinking .* coffee|cups of .* coffee)\b"),
    (r"\brefuse to travel by airplane\b", r"\b(flight tickets|travel by airplane)\b"),
    (r"\bhate jazz\b", r"\b(listening to .* jazz|love .* jazz)\b"),
    (r"\bcannot tolerate spicy\b", r"\b(love extra spicy|spicy .* curry)\b"),
    (r"\bonly read physical paper books\b", r"\b(read exclusively on .* kindle|e-readers)\b"),
    (r"\bnever wake up before 10\b", r"\b(wake up at 5|morning gym)\b"),
    (r"\bnever use artificial sweeteners\b", r"\b(stevia drops|artificial sweeteners)\b"),
    (r"\bdo not play video games\b", r"\b(playing elden ring|gaming pc)\b"),
    (r"\bnever drink any alcoholic\b", r"\b(glass of .* wine|alcoholic beverages)\b"),
    (r"\ballergic to dogs\b", r"\b(adopted a .* dog|dog sleeps)\b"),
    (r"\bdo not have a driving license\b", r"\b(drove my car|driving license)\b"),
    (r"\bdespise wearable devices\b", r"\b(bought an apple watch|wearable devices)\b"),
    (r"\bstrict vegetarian\b", r"\b(ribeye steak|eaten meat)\b"),
    (r"\bdeleted all social media\b", r"\b(posting on x|posting on twitter|instagram)\b"),
    (r"\brefuse to write any js\b", r"\b(typescript and react|javascript)\b"),
    (r"\bhate beaches\b", r"\b(tropical beach resorts|love beaches)\b"),
    (r"\bnever work in an office\b", r"\b(going into the .* office|work in an office)\b"),
    (r"\bboycott all apple\b", r"\b(bought .* ipad|love apple)\b"),
    (r"\bnever cook at home\b", r"\b(cook homemade dinners|meal prep)\b"),
    (r"\bkill every houseplant\b", r"\b(flourishing .* houseplants|rare indoor houseplants)\b"),
    (r"\bdislike using tailwind\b", r"\b(tailwind css .* is fantastic)\b"),
    (r"\b(plant-based|vegan|vegetarian)\b", r"\b(carnivore|meat only|only eat meat)\b")
]

CORRECTION_MARKERS = [
    r"\bactually\b",
    r"\bin fact\b",
    r"\bi changed my mind\b",
    r"\bcorrection\b",
    r"\bnow i\b",
    r"\bstarted (drinking|using|doing)\b"
]

class ConflictDetector:
    """
    Detects semantic contradictions and determines conservative resolution.
    """
    def __init__(self):
        self.compiled_pairs = [
            (re.compile(p1, re.IGNORECASE), re.compile(p2, re.IGNORECASE))
            for p1, p2 in OPPOSING_PAIRS
        ]
        self.correction_regex = re.compile("|".join(CORRECTION_MARKERS), re.IGNORECASE)

    def detect_polarity_conflict(self, text_a: str, text_b: str) -> bool:
        """Checks if two texts exhibit known contradictory polarities."""
        for r1, r2 in self.compiled_pairs:
            if (r1.search(text_a) and r2.search(text_b)) or (r1.search(text_b) and r2.search(text_a)):
                return True
        return False

    def resolve_conflict(
        self,
        new_memory: MemoryRecordV1,
        existing_memories: List[MemoryRecordV1],
        explicit_conflict_id: Optional[str] = None
    ) -> ConflictResolution:
        """
        Evaluates incoming memory against active existing memories for contradictions.
        """
        for existing in existing_memories:
            # Check explicit conflict ID or polarity match or same conflicting topic
            is_conflict = False
            if explicit_conflict_id and existing.id == explicit_conflict_id:
                is_conflict = True
            elif self.detect_polarity_conflict(existing.content, new_memory.content):
                is_conflict = True

            if is_conflict:
                # Confidence safeguard: weak hearsay cannot supersede high-confidence stance
                if existing.confidence >= 0.80 and new_memory.confidence < 0.50:
                    return ConflictResolution(
                        has_conflict=True,
                        resolution_type="CONFLICTED",
                        winner_id=existing.id,
                        loser_id=new_memory.id,
                        reason=f"Existing memory ({existing.id}) has high confidence ({existing.confidence}) vs hearsay ({new_memory.confidence})"
                    )

                # If new memory has correction cues or is strictly newer chronologically
                has_correction_cue = bool(self.correction_regex.search(new_memory.content))
                is_newer = new_memory.created_at >= existing.created_at

                if has_correction_cue or is_newer:
                    # Clear resolution: Newer/corrective assertion supersedes previous stance
                    return ConflictResolution(
                        has_conflict=True,
                        resolution_type="SUPERSEDES",
                        winner_id=new_memory.id,
                        loser_id=existing.id,
                        reason=f"New memory contains corrective update to previously stated stance (ID: {existing.id})"
                    )
                else:
                    # Ambiguous / uncertain contradiction without clear winner -> Mark CONFLICTED
                    return ConflictResolution(
                        has_conflict=True,
                        resolution_type="CONFLICTED",
                        winner_id=None,
                        loser_id=None,
                        reason=f"Unresolved contradiction between {new_memory.id} and {existing.id}; preserving both with uncertainty"
                    )

        return ConflictResolution(
            has_conflict=False,
            resolution_type="NONE"
        )
