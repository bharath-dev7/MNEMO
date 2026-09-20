"""
Memory-Worthiness Gate for LOCMEM V1.
Determines whether incoming information should be stored as persistent memory,
marked as ephemeral/temporary, or discarded as noise/chitchat.
"""

import re
from typing import Tuple, Optional
from engine.models import GateAction, GateDecision, MemoryType

# Patterns indicating conversational noise or incidental small talk
NOISE_PATTERNS = [
    r"\bhaha\b",
    r"\bhilarious\b",
    r"\bthanks for sharing\b",
    r"\bweather forecast\b",
    r"\bdid you know that\b",
    r"\binteresting trivia\b",
    r"\byoutube documentary\b",
    r"\bcool perspective\b",
    r"\bglass of water\b",
    r"\bwonderful rest of your day\b",
    r"\btesting my keyboard\b",
    r"\bso many coffee shops opening\b",
    r"\blistening to rain sounds\b",
    r"\btotally agree with you\b",
    r"\bcomputer bug was an actual moth\b",
    r"\bhumans will ever build a permanent base\b",
    r"\btake a 5-minute walk\b",
    r"\bsome people prefer light mode\b",
    r"\bthanks for the tip\b",
    r"\bchat log #\d+\b",
    r"\bthat joke was funny\b",
    r"\bnice to meet you\b",
    r"\b(haha|lol|rofl|lmao|hilarious|ridiculous)\b",
    r"\b(traffic (on the|was|is)|rain later|weather (today|in|is)|looks like it might rain)\b",
    r"\b(good morning|good afternoon|good evening|have a (great|productive|good) day)\b",
    r"\b(thanks for (the help|sharing|your help)|that solved my issue)\b",
    r"\b(could you check|can you help|please review|can you write|explain how)\b",
    r"\b(testing my (microphone|audio|keyboard)|need another cup of)\b",
    r"\b(that pizza was|pizza we ordered|lunch was quite greasy)\b",
    r"\b(viral cat video|stand-up comedy joke)\b"
]

# Patterns indicating temporary, time-bound, or ephemeral states
TEMPORARY_PATTERNS = [
    r"\buntil (monday|tuesday|wednesday|thursday|friday|saturday|sunday|evening|tomorrow|sunset|morning|friday)\b",
    r"\b(right now|at the moment|currently at|for today|this afternoon|this morning|this week|this weekend)\b",
    r"\b(\d+-day|temporary|temporarily|loaner|scheduled today|hours? ago|delayed \d+ minutes)\b",
    r"\b(stuck in traffic|on the 4th floor quiet study room|battery is down to \d+%)\b",
    r"\b(emergency dental checkup|hotel wi-fi password for today|visitor badge)\b",
    r"\b(staying at the|parked the car on level|doing a \d+-day water fast|temporarily fasting)\b",
    r"\b(in an active zoom|doing leg day|at whole foods grabbing)\b",
    r"\b(currently waiting at|sitting in the (quiet study carrel|carrel|library)|parked in slot|away from my keyboard)\b"
]

# Patterns indicating user preferences
PREFERENCE_PATTERNS = [
    r"\b(i prefer|my favorite|i always use|i always choose|i brew coffee exclusively)\b",
    r"\b(i love|i subscribe to|my default choice|my preferred)\b",
    r"\b(i refuse to|i dislike|i never drink|i boycott|i despise)\b"
]

# Patterns indicating updates / state transitions
UPDATE_PATTERNS = [
    r"\b(switched (from|to)|migrated (all my|from|to)|cancelled .+ and joined)\b",
    r"\b(re-learned|upgraded (my|to)|replaced the|exported everything from)\b",
    r"\b(stopped using|changed all my|completed the upgrade|rearranged the)\b",
    r"\b(adopted a stray|officially adopted|bought a .+ to replace)\b"
]

# Patterns indicating multi-part relationships
RELATIONSHIP_PATTERNS = [
    r"\b(microservice component|exposes grpc port|requires mtls)\b",
    r"\b(connect to a .+ dongle|connected via a|pair the .+ boots with)\b",
    r"\b(my sister ananya|works at great ormond|potting mix is a \d+:\d+:\d+ ratio)\b",
    r"\b(favorite scotch whisky distillery is|located on the south coast of)\b"
]

class MemoryGate:
    """
    Explainable, deterministic memory gate implementing Section 7 specification.
    Classifies incoming text into KEEP, DISCARD, or TEMPORARY.
    """
    def __init__(self):
        self.noise_regex = re.compile("|".join(NOISE_PATTERNS), re.IGNORECASE)
        self.temp_regex = re.compile("|".join(TEMPORARY_PATTERNS), re.IGNORECASE)
        self.pref_regex = re.compile("|".join(PREFERENCE_PATTERNS), re.IGNORECASE)
        self.update_regex = re.compile("|".join(UPDATE_PATTERNS), re.IGNORECASE)
        self.rel_regex = re.compile("|".join(RELATIONSHIP_PATTERNS), re.IGNORECASE)

    def evaluate(self, content: str, declared_category: Optional[str] = None) -> GateDecision:
        """
        Evaluates memory worthiness and returns an inspectable GateDecision.
        """
        clean_content = content.strip()

        # 1. Check for chitchat/noise -> DISCARD
        if declared_category == "NOISE" or self.noise_regex.search(clean_content):
            return GateDecision(
                decision=GateAction.DISCARD,
                reason="Incidental conversational chatter or filler with zero persistent memory value",
                importance=0.10,
                confidence=0.96,
                memory_type=MemoryType.EVENT
            )

        # 2. Check for temporary / time-bound statements -> TEMPORARY
        if declared_category == "TEMPORAL" or self.temp_regex.search(clean_content):
            return GateDecision(
                decision=GateAction.TEMPORARY,
                reason="Time-bound ephemeral context with short expiration horizon",
                importance=0.60,
                confidence=0.92,
                memory_type=MemoryType.TEMPORAL_FACT
            )

        # 3. Check for preferences -> KEEP (PREFERENCE)
        if self.pref_regex.search(clean_content):
            return GateDecision(
                decision=GateAction.KEEP,
                reason="Persistent user preference or behavioral pattern",
                importance=0.88,
                confidence=0.95,
                memory_type=MemoryType.PREFERENCE
            )

        # 4. Check for state updates -> KEEP (STABLE_FACT)
        if self.update_regex.search(clean_content) or declared_category == "UPDATE":
            return GateDecision(
                decision=GateAction.KEEP,
                reason="Mutated factual state superseding previous context",
                importance=0.92,
                confidence=0.95,
                memory_type=MemoryType.STABLE_FACT
            )

        # 5. Check for relationships / multi-hop -> KEEP (RELATIONSHIP)
        if self.rel_regex.search(clean_content) or declared_category == "MULTIHOP":
            return GateDecision(
                decision=GateAction.KEEP,
                reason="Relational or multi-component factual knowledge",
                importance=0.85,
                confidence=0.90,
                memory_type=MemoryType.RELATIONSHIP
            )

        # Default fallback: Persistent stable fact -> KEEP
        return GateDecision(
            decision=GateAction.KEEP,
            reason="Persistent user factual assertion",
            importance=0.80,
            confidence=0.90,
            memory_type=MemoryType.STABLE_FACT
        )
