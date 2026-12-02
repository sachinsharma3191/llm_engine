/** Shape of GET /v1/status, read through the console proxy. */

export interface LastSwitch {
  model_id: string;
  finished: number;
  release?: number;
  build?: number;
  install?: number;
}

export interface JobRow {
  id: string;
  kind: string;
  model_id: string;
  status: string;
  progress: number | null;
  error: string | null;
  created: number;
  finished: number | null;
}

export interface SystemStatus {
  active: string | null;
  loading: string | null;
  last_error: string | null;
  state_db: { backend: string; reachable: boolean };
  cache: { enabled: boolean; reachable: boolean };
  disk: { free_bytes: number; total_bytes: number } | null;
  last_switch: LastSwitch | null;
  recent_jobs: JobRow[];
}

export async function fetchStatus(): Promise<SystemStatus> {
  const response = await fetch("/api/status", { cache: "no-store" });
  if (!response.ok) throw new Error(`status unavailable (${response.status})`);
  return (await response.json()) as SystemStatus;
}

/** Seconds with one decimal, or a dash when a phase was not recorded. */
export function seconds(value: number | undefined): string {
  return value === undefined ? "—" : `${value.toFixed(2)} s`;
}
