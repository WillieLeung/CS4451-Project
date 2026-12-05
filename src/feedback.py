# Represents user feedback on a music recommendation
from dataclasses import dataclass

@dataclass
class Feedback:
    genre: str
    intensity: str
    enjoyed: bool
    appropriate: bool