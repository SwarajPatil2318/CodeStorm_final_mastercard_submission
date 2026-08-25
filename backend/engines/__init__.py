"""
Red-Team Attack Generation Engines
===================================
Five engines that synthesise realistic fraud vectors for adversarial testing.

Engines
-------
- card_testing        : BIN-attack & card-number enumeration
- social_engineering  : phishing / vishing scenario generation
- account_takeover    : credential-stuffing & session-hijack simulation
- synthetic_identity  : fabricated-identity construction
- transaction_laundering : structuring & layering pattern generation
"""

from .engine_card_testing import CardTestingEngine
from .engine_social_engineering import SocialEngineeringEngine
from .engine_account_takeover import AccountTakeoverEngine
from .engine_synthetic_identity import SyntheticIdentityEngine
from .engine_transaction_laundering import TransactionLaunderingEngine

__all__ = [
    "CardTestingEngine",
    "SocialEngineeringEngine",
    "AccountTakeoverEngine",
    "SyntheticIdentityEngine",
    "TransactionLaunderingEngine",
]
