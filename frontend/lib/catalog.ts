/** Client helpers for the model catalog and model control. Everything goes through same-origin routes. */

export interface CatalogModel {
  id: string;
  architecture: string;
  params_billion: number;
  chat: boolean;
  gated: boolean;
  tested: boolean;
  note: string;
  installed: boolean;
  active: boolean;
  download: DownloadProgress | null;
}

export interface DownloadProgress {
  downloaded_bytes: number;
  total_bytes: number | null;
  progress: number | null;
}

export interface Catalog {
  active: string | null;
  loading: string | null;
  last_error: string | null;
  models: CatalogModel[];
}

export interface JobStatus {
  job_id: string;
  kind: string;
  model_id: string;
  status: "running" | "done" | "failed";
  progress: number | null;
  error: string | null;
}

async function failure(response: Response): Promise<Error> {
  try {
    const body = (await response.json()) as { error?: { message?: string } };
    return new Error(body.error?.message ?? `request failed with status ${response.status}`);
  } catch {
    return new Error(`request failed with status ${response.status}`);
  }
}

export async function fetchCatalog(): Promise<Catalog> {
  const response = await fetch("/api/catalog", { cache: "no-store" });
  if (!response.ok) throw await failure(response);
  return (await response.json()) as Catalog;
}

export interface DeleteResult {
  model_id: string;
  freed_bytes: number;
}

/** Remove a downloaded model from disk. Synchronous: the server answers when the files are gone. */
export async function deleteModel(modelId: string): Promise<DeleteResult> {
  const response = await fetch("/api/admin/delete", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ model_id: modelId }),
  });
  if (!response.ok) throw await failure(response);
  return (await response.json()) as DeleteResult;
}

export async function startJob(action: "download" | "load", modelId: string): Promise<string> {
  const response = await fetch(`/api/admin/${action}`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ model_id: modelId }),
  });
  if (!response.ok) throw await failure(response);
  return ((await response.json()) as { job_id: string }).job_id;
}

export async function jobStatus(jobId: string): Promise<JobStatus> {
  const response = await fetch(`/api/jobs/${jobId}`, { cache: "no-store" });
  if (!response.ok) throw await failure(response);
  return (await response.json()) as JobStatus;
}

/** Human-readable size: 512 B, 37.2 MB, 14.5 GB. */
export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  const units = ["KB", "MB", "GB", "TB"];
  let value = bytes / 1024;
  let unit = 0;
  while (value >= 1024 && unit < units.length - 1) {
    value /= 1024;
    unit += 1;
  }
  return `${value.toFixed(value < 10 ? 1 : 0)} ${units[unit]}`;
}

/** Percent for display, or null when the total is unknown. */
export function percentOf(progress: DownloadProgress | null): number | null {
  if (!progress || progress.progress === null) return null;
  return Math.min(99, Math.floor(progress.progress * 100));
}
