"""Collecting benchmark rows and writing them out.

A report carries the environment it was produced in alongside the numbers,
because a latency without a device, a torch version and a seed is not a
result anyone can act on or reproduce.
"""

import csv
import json
import platform
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone

import torch

PASS = "PASS"
SKIPPED = "SKIPPED"
FAILED = "FAILED"

STATUSES = (PASS, SKIPPED, FAILED)


def environment_metadata(seed: int | None = None) -> dict:
    """Everything needed to interpret or reproduce a run."""

    devices = {
        "cpu": True,
        "mps": torch.backends.mps.is_available(),
        "cuda": torch.cuda.is_available(),
    }

    if torch.cuda.is_available():
        devices["cuda_device_name"] = torch.cuda.get_device_name(0)

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "torch_version": torch.__version__,
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "devices": devices,
        "random_seed": seed,
    }


@dataclass
class BenchmarkReport:
    """Rows plus the context they were measured in."""

    name: str
    profile: str
    seed: int | None = None

    settings: dict = field(default_factory=dict)
    model: dict = field(default_factory=dict)

    rows: list[dict] = field(default_factory=list)

    def add(self, row: dict) -> None:

        status = row.get("status")

        if status not in STATUSES:
            raise ValueError(
                f"Row status must be one of {STATUSES}, got {status!r}"
            )

        self.rows.append(row)

    def add_pass(self, **row) -> None:
        self.add({**row, "status": PASS})

    def add_skip(self, reason: str, **row) -> None:
        self.add({**row, "status": SKIPPED, "reason": reason})

    def add_failure(self, error: BaseException, **row) -> None:
        self.add(
            {
                **row,
                "status": FAILED,
                "reason": f"{type(error).__name__}: {error}",
            }
        )

    # ------------------------------------------------------------------
    # Reading
    # ------------------------------------------------------------------

    def of_status(self, status: str) -> list[dict]:
        return [row for row in self.rows if row.get("status") == status]

    @property
    def totals(self) -> dict:
        return {
            "total": len(self.rows),
            "successful": len(self.of_status(PASS)),
            "skipped": len(self.of_status(SKIPPED)),
            "failed": len(self.of_status(FAILED)),
        }

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "profile": self.profile,
            "environment": environment_metadata(self.seed),
            "settings": self.settings,
            "model": self.model,
            "totals": self.totals,
            "rows": self.rows,
        }

    # ------------------------------------------------------------------
    # Writing
    # ------------------------------------------------------------------

    def write_json(self, path) -> None:

        with open(path, "w", encoding="utf-8") as handle:
            json.dump(self.as_dict(), handle, indent=2, default=str)

    def write_csv(self, path) -> None:
        """One row per case. Columns are the union of every row's keys, so a
        skipped case still lines up with a successful one."""

        if not self.rows:
            return

        columns: list[str] = []

        for row in self.rows:
            for key in row:
                if key not in columns:
                    columns.append(key)

        with open(path, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()

            for row in self.rows:
                writer.writerow(
                    {key: row.get(key, "") for key in columns}
                )

    def print_totals(self) -> None:

        totals = self.totals

        print(f"\nTotal tests: {totals['total']}")
        print(f"Successful:  {totals['successful']}")
        print(f"Skipped:     {totals['skipped']}")
        print(f"Failed:      {totals['failed']}")

        for row in self.of_status(SKIPPED):
            print(f"{SKIPPED}: {row.get('case', '?')} - {row.get('reason')}")

        for row in self.of_status(FAILED):
            print(f"{FAILED}: {row.get('case', '?')} - {row.get('reason')}")


def print_table(rows: list[dict], columns: list[tuple[str, str, str]]) -> None:
    """Print selected columns as (key, heading, format).

    Widths are measured from the rendered values, so a long case name widens
    its column instead of running into the next one.
    """

    if not rows:
        print("  (no rows)")
        return

    rendered = []

    for row in rows:
        cells = []
        for key, _heading, spec in columns:
            value = row.get(key)

            if value is None:
                cells.append("-")
            elif spec:
                try:
                    cells.append(format(value, spec))
                except (TypeError, ValueError):
                    cells.append(str(value))
            else:
                cells.append(str(value))

        rendered.append(cells)

    widths = [
        max(len(heading), max(len(cells[index]) for cells in rendered)) + 2
        for index, (_key, heading, _spec) in enumerate(columns)
    ]

    header = "".join(
        f"{heading:<{widths[index]}}"
        if index == 0
        else f"{heading:>{widths[index]}}"
        for index, (_key, heading, _spec) in enumerate(columns)
    )

    print(header)
    print("-" * len(header))

    for cells in rendered:
        print(
            "".join(
                f"{text:<{widths[index]}}"
                if index == 0
                else f"{text:>{widths[index]}}"
                for index, text in enumerate(cells)
            )
        )
