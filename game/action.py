
from dataclasses import dataclass

from game.card import Card


@dataclass(frozen=True, eq=False)
class Action:

    card: Card
    captured: tuple[Card, ...] = ()

    @property
    def is_capture(self) -> bool:
        return len(self.captured) > 0

    def _key(self) -> tuple[Card, tuple[int, ...]]:
        # Two actions are the same move when they play the same card and
        # capture the same cards, whatever order `captured` is listed in.
        # Sorting (rather than using a set) keeps duplicated cards distinct,
        # so an action that lists a table card twice never equals a legal one.
        return (
            self.card,
            tuple(sorted(c.id for c in self.captured))
        )

    def __eq__(self, other: object) -> bool:

        if not isinstance(other, Action):
            return NotImplemented

        return self._key() == other._key()

    def __hash__(self) -> int:
        return hash(self._key())

    def __str__(self) -> str:

        if not self.is_capture:
            return f"Play {self.card} without capture"

        captured_cards = ", ".join(
            str(card) for card in self.captured
        )

        return f"Play {self.card} -> Capture [{captured_cards}]"
