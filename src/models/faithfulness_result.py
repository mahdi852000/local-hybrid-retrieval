from dataclasses import dataclass


@dataclass
class ClaimResult:

    claim: str
    supported: bool
    evidence: str


@dataclass
class FaithfulnessResult:

    claims: list[ClaimResult]

    @property
    def score(self) -> float | None:

        if not self.claims:
            return None

        supported_count = sum(
            claim.supported
            for claim in self.claims
        )

        return supported_count / len(self.claims)