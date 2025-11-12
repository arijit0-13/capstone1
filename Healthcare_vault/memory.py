# memory.py
import json
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.chat_history import BaseChatMessageHistory
from typing import List

class PrefsMemory(BaseChatMessageHistory):
    """
    Minimal in-process memory that extracts 'privacy' / preferences into a dict.
    You can swap storage for Redis by serializing self.prefs.
    """
    def __init__(self):
        self.messages = []
        self.prefs = {}  # e.g., {"privacy_focus": True, "jurisdiction": "US"}

    def add_message(self, role: str, content: str):
        # store
        self.messages.append({"role": role, "content": content})
        # try extract simple preferences heuristically
        self._extract_prefs(role, content)

    def _extract_prefs(self, role, content):
        text = content.lower()
        if "privacy focus" in text or "focus on privacy" in text:
            self.prefs["privacy_focus"] = True
        if "jurisdiction:" in text:
            # parse like "jurisdiction: US"
            try:
                jr = text.split("jurisdiction:")[1].strip().split()[0].upper()
                self.prefs["jurisdiction"] = jr
            except Exception:
                pass

    def get_messages(self) -> List[dict]:
        return self.messages

    def to_dict(self):
        return {"messages": self.messages, "prefs": self.prefs}
