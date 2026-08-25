"""
Blue-Team Detection Lanes & Orchestrator
==========================================
Five parallel detection lanes plus an orchestrator that fuses their
signals into a final risk verdict.

Lanes
-----
- velocity     : transaction velocity & frequency analysis
- behavioral   : user-behaviour profiling & anomaly detection
- network      : graph / network-based fraud pattern detection
- rule_based   : deterministic rules & blacklists
- ml_model     : ML-model scoring lane

Orchestrator
------------
Collects lane scores, applies weighting, and emits a unified decision.
"""

from .lane_velocity import VelocityLane
from .lane_behavioral import BehavioralLane
from .lane_network import NetworkLane
from .lane_rule_based import RuleBasedLane
from .lane_ml_model import MLModelLane
from .orchestrator import DefenseOrchestrator

__all__ = [
    "VelocityLane",
    "BehavioralLane",
    "NetworkLane",
    "RuleBasedLane",
    "MLModelLane",
    "DefenseOrchestrator",
]
