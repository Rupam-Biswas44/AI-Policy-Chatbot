
from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Dict, Any
import re

@dataclass
class Turn:
    user: str
    assistant: str | None = None
    topic: str | None = None

@dataclass
class Memory:
    turns: List[Turn] = field(default_factory=list)
    last_topic: str | None = None

    def add_turn(self, user_msg: str, assistant_msg: str | None = None, topic: str | None = None):
        self.turns.append(Turn(user=user_msg, assistant=assistant_msg, topic=topic))
        if topic:
            self.last_topic = topic

    def infer_topic(self, text: str) -> str | None:
        # topic detection and expantion
        keywords = {
            "budget": ["budget", "surplus", "deficit"],
            "debt": ["debt", "borrowings", "interest", "net interest"],
            "infrastructure": ["infrastructure", "capital works", "assets", "plant", "equipment"],
            "tax": ["tax", "taxation", "GSP"],
            "net_assets": ["net assets", "balance sheet", "liabilities", "assets"],
            "superannuation": ["superannuation", "PSS", "liability", "2039", "2040"],
            "credit_rating": ["triple a", "credit rating"],
        }
        t = text.lower()
        for topic, kws in keywords.items():
            if any(k in t for k in kws):
                return topic
        return None

    def resolve_followup(self, query: str) -> str:
        # If the question is too short or not clear, go with last topic context
        q = query.strip()
        if len(q.split()) < 5 and self.last_topic:
            return f"{q} (context: {self.last_topic})"
        return q
