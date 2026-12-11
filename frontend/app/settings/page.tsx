import Link from "next/link";

export const dynamic = "force-static";

/** Settings hub. Operator tools and reports are reached from here. */
export default function SettingsPage() {
  return (
    <main className="admin-shell">
      <header className="admin-header">
        <div>
          <p className="admin-eyebrow">Settings</p>
          <h1>Settings</h1>
          <p className="admin-lede">Reports about the engine, and the admin tools for the people who run it.</p>
        </div>
        <Link className="admin-back" href="/">← Console</Link>
      </header>
      <div className="admin-tiles">
        <Link className="admin-tile" href="/models">
          <span className="admin-tile-icon" aria-hidden>🧠</span>
          <strong>Models</strong>
          <span>Download, load and switch the models the engine serves.</span>
        </Link>
        <Link className="admin-tile" href="/reports">
          <span className="admin-tile-icon" aria-hidden>📊</span>
          <strong>Reports</strong>
          <span>Requests, latency, throughput, errors and capacity from the running engine.</span>
        </Link>
        <Link className="admin-tile" href="/admin">
          <span className="admin-tile-icon" aria-hidden>🛠</span>
          <strong>Admin</strong>
          <span>Model settings for the chat, and load tests against the engine.</span>
        </Link>
      </div>
    </main>
  );
}
