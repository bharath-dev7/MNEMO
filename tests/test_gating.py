"""
Unit tests for Memory Gate (engine/gating.py).
"""

from engine.gating import MemoryGate
from engine.models import GateAction, MemoryType

def test_gate_keep_preference():
    gate = MemoryGate()
    decision = gate.evaluate("I prefer Python for backend development.")
    assert decision.decision == GateAction.KEEP
    assert decision.memory_type == MemoryType.PREFERENCE
    assert decision.importance >= 0.8
    assert decision.confidence >= 0.9

def test_gate_discard_noise():
    gate = MemoryGate()
    decision = gate.evaluate("Haha, that joke was funny, thanks for sharing!")
    assert decision.decision == GateAction.DISCARD
    assert decision.importance <= 0.2
    assert "chatter" in decision.reason.lower() or "incidental" in decision.reason.lower()

def test_gate_temporary_statement():
    gate = MemoryGate()
    decision = gate.evaluate("I am staying at the Grand Hyatt downtown until Thursday evening.")
    assert decision.decision == GateAction.TEMPORARY
    assert decision.memory_type == MemoryType.TEMPORAL_FACT
    assert "ephemeral" in decision.reason.lower() or "time-bound" in decision.reason.lower()

def test_gate_mutation_update():
    gate = MemoryGate()
    decision = gate.evaluate("I cancelled Planet Fitness and joined an Equinox gym near my office.")
    assert decision.decision == GateAction.KEEP
    assert decision.importance >= 0.85

def test_gate_declared_category_override():
    gate = MemoryGate()
    decision = gate.evaluate("Random test string", declared_category="NOISE")
    assert decision.decision == GateAction.DISCARD
