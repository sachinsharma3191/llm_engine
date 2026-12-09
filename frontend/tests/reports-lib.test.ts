import { describe, expect, it } from "vitest";
import {
  appendSample,
  bucketBars,
  formatBurn,
  formatPercent,
  formatSeconds,
  gaugePoints,
  ratePoints,
  type HistogramView,
  type Sample,
} from "@/lib/reports";

const sample = (t: number, tokens: number, attempted = 0): Sample => ({ t, tokens, attempted, queue: 0, active: 0 });

describe("ratePoints", () => {
  it("turns successive counter samples into per-second rates", () => {
    const window = [sample(0, 0), sample(2, 40), sample(3, 100)];
    expect(ratePoints(window, (s) => s.tokens)).toEqual([
      { t: 2, v: 20 },
      { t: 3, v: 60 },
    ]);
  });

  it("skips an interval where the counter went backwards, such as after a model switch", () => {
    const window = [sample(0, 500), sample(1, 10), sample(2, 30)];
    expect(ratePoints(window, (s) => s.tokens)).toEqual([{ t: 2, v: 20 }]);
  });

  it("skips intervals with no elapsed time instead of dividing by zero", () => {
    const window = [sample(5, 1), sample(5, 9)];
    expect(ratePoints(window, (s) => s.tokens)).toEqual([]);
  });
});

describe("appendSample", () => {
  it("keeps a bounded window for the same model", () => {
    let window: Sample[] = [];
    for (let i = 0; i < 5; i += 1) {
      window = appendSample(window, sample(i, i), "m", "m", 3);
    }
    expect(window.map((s) => s.t)).toEqual([2, 3, 4]);
  });

  it("restarts the window when the model changes", () => {
    const window = appendSample([sample(0, 1), sample(1, 2)], sample(2, 0), "other", "m");
    expect(window).toHaveLength(1);
    expect(window[0].t).toBe(2);
  });
});

describe("gaugePoints", () => {
  it("keeps every sample as it is", () => {
    expect(gaugePoints([sample(1, 0), sample(2, 0)], (s) => s.tokens)).toEqual([
      { t: 1, v: 0 },
      { t: 2, v: 0 },
    ]);
  });
});

describe("bucketBars", () => {
  it("turns cumulative bucket counts into per-bucket bars with an overflow bar", () => {
    const view: HistogramView = {
      count: 6,
      sum_seconds: 0,
      mean_seconds: null,
      quantiles: { p50: null, p90: null, p95: null, p99: null },
      buckets: [
        { le: 0.5, count: 2 },
        { le: 1, count: 5 },
      ],
      above_max_bucket: 1,
    };
    expect(bucketBars(view)).toEqual([
      { label: "≤ 500 ms", value: 2 },
      { label: "≤ 1.00 s", value: 3 },
      { label: "> 1.00 s", value: 1 },
    ]);
  });
});

describe("formatting", () => {
  it("shows a dash for unknown values rather than zero", () => {
    expect(formatSeconds(null)).toBe("—");
    expect(formatPercent(null)).toBe("—");
    expect(formatBurn(null)).toBe("not enough events");
  });

  it("chooses milliseconds below one second", () => {
    expect(formatSeconds(0.25)).toBe("250 ms");
    expect(formatSeconds(2.5)).toBe("2.50 s");
    expect(formatPercent(0.9921, 2)).toBe("99.21%");
    expect(formatBurn(1.5)).toBe("1.50×");
  });
});
