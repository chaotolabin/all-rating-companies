from dataclasses import dataclass
from typing import Tuple

@dataclass
class TierRange:
    """Represents a tier range with count and boundaries."""
    tier: str
    count: int
    range: Tuple[float | str, float | str]
