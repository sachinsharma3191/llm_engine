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
