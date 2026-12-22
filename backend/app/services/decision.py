"""Ordinal, claim-local decisions. Components are necessary parts of one assertion."""
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, computed_field, field_validator


class Evidence(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    passage: str = Field(min_length=1)
    url: str
    origin: str = Field(min_length=1)
    direction: Literal[-1, 0, 1]
    R: Literal[0, 1, 2]
    A: Literal[0, 1, 2]
    T: Literal[0, 1, 2]
    D: Literal[0, 1, 2]
    reasons: dict[str, str]
    establishes: list[int]
    disproves: list[int]

    @field_validator("direction", "R", "A", "T", "D", mode="before")
    @classmethod
    def ordinal(cls, value):
        if type(value) is not int:
            raise ValueError("An integer ordinal is required")
        return value

    @computed_field
    @property
    def Q(self) -> int:
        return min(self.R, self.A, self.T, self.D)


def sufficiency(items, required, direction):
    covered = set()
    for item in items:
        if item.direction != direction or not item.Q:
            continue
        if direction == -1 and required.intersection(item.disproves):
            return 2
        covered.update(required.intersection(item.establishes))
    if direction == 1 and required and covered == required:
        return 2
    return int(bool(covered))


def directional(items, components, direction):
    required = set(range(len(components)))
    # Union of established facts is idempotent, including syndicated copies.
    strong = [e for e in items if e.Q == 2]
    if sufficiency(strong, required, direction) == 2:
        return 2
    partial = [e for e in items if e.Q >= 1]
    return int(sufficiency(partial, required, direction) >= 1)


def label(plus, minus):
    if plus == minus == 2:
        return "Conflicting Evidence"
    if plus == 2:
        return "Supported"
    if minus == 2:
        return "Contradicted"
    return "Insufficient Evidence"


def assess(components, items):
    plus, minus = (directional(items, components, d) for d in (1, -1))
    covered = {i for e in items if e.direction == 1 and e.Q == 2 for i in e.establishes}
    return dict(S_plus=plus, S_minus=minus, label=label(plus, minus),
                missing_support=[c for i, c in enumerate(components) if i not in covered],
                evidence=[e.model_dump() for e in items])


def community(votes):
    votes = [v for v in votes if v is not None]
    return {"count": len(votes), "agreement": 100 * sum(votes) / len(votes) if votes else None}
