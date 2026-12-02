"""Service-level objectives and the goodput rule.

A request counts toward goodput only if it completed and every configured limit
holds. A limit whose metric is unavailable (a one-token output has no TPOT) is not
violated; the rule is stated here so reports can say so.
"""

from dataclasses import asdict, dataclass

from .records import RequestRecord


@dataclass(frozen=True)
class SLO:
    ttft_ms: float | None = None
    tpot_ms: float | None = None
    e2e_ms: float | None = None

    def meets(self, record: RequestRecord) -> bool:
        if record.outcome != "completed":
            return False
        checks = (
            (self.ttft_ms, record.ttft()),
            (self.tpot_ms, record.tpot()),
            (self.e2e_ms, record.e2e()),
        )
        for limit, value in checks:
            # Limits are inclusive. Rounding absorbs float noise such as 0.4 * 1000 = 400.00000000000006.
            if (
                limit is not None
                and value is not None
                and round(value * 1000.0, 9) > limit
            ):
                return False
        return True

    def as_dict(self) -> dict:
        return asdict(self)
