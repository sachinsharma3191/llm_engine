"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import {
  DEFAULT_TEMPERATURE,
  TEMPERATURE_RANGE,
  readTemperature,
  saveTemperature,
} from "@/lib/preferences";

/** Admin area. Model settings for the chat and the operator tools live here. */
export default function AdminIndex() {
  const [temperature, setTemperature] = useState(DEFAULT_TEMPERATURE);
  const [saved, setSaved] = useState<"idle" | "saved" | "invalid">("idle");

  useEffect(() => {
    setTemperature(readTemperature(window.localStorage));
  }, []);

  function update(raw: string) {
    const value = Number(raw);
    setTemperature(value);
    setSaved(saveTemperature(window.localStorage, value) ? "saved" : "invalid");
  }

  return (
    <main className="admin-shell">
      <header className="admin-header">
        <div>
          <p className="admin-eyebrow">
            <Link href="/settings">Settings</Link> / Admin
          </p>
          <h1>Admin</h1>
          <p className="admin-lede">Operator tools. Load tests need the engine’s admin token, held on the server.</p>
        </div>
        <Link className="admin-back" href="/">← Console</Link>
      </header>

      <section className="lt-card">
        <div className="lt-card-head">
          <h2>Model settings</h2>
          <span className={saved === "invalid" ? "lt-pill lt-pill-warn" : "lt-pill lt-pill-ok"}>
            {saved === "saved" ? "Saved in this browser" : saved === "invalid" ? "Out of range" : "Applies to new chat messages"}
          </span>
        </div>
        <label className="lt-field">
          <span>
            Temperature ({TEMPERATURE_RANGE.min}–{TEMPERATURE_RANGE.max})
          </span>
          <input
            type="number"
            min={TEMPERATURE_RANGE.min}
            max={TEMPERATURE_RANGE.max}
            step={0.1}
            value={temperature}
            onChange={(event) => update(event.target.value)}
          />
        </label>
        <p className="lt-hint">Higher values give more varied answers. The chat reads this setting in this browser.</p>
      </section>

      <div className="admin-tiles">
        <Link className="admin-tile" href="/admin/loadtests">
          <span className="admin-tile-icon" aria-hidden>⚡</span>
          <strong>Load tests</strong>
          <span>Drive traffic at the engine and read latency, throughput and goodput.</span>
        </Link>
      </div>
    </main>
  );
}
