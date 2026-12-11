import Link from "next/link";

export const dynamic = "force-static";

/** Admin area. Operator tools live here, apart from the chat console. */
export default function AdminIndex() {
  return (
    <main className="admin-shell">
      <header className="admin-header">
        <div>
          <p className="admin-eyebrow">Admin</p>
          <h1>Operator tools</h1>
          <p className="admin-lede">Tools for the people who run this engine. They need the engine’s admin token on the server.</p>
        </div>
        <Link className="admin-back" href="/">← Console</Link>
      </header>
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
