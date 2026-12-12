"""Register a verified plugin together with its dedicated interpreter before use."""
from typing import Protocol

class MatchAdapter(Protocol):
    def infer(self,row):
        """Return original-pixel metadata and arrays for one previously authorized directed pair."""
        ...

def plugin_status(name):
    from common import config
    spec=config("methods")["methods"].get(name)
    if spec is None: raise KeyError(name)
    return spec.get("status",spec.get("mode","registered"))
