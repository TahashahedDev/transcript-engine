import { resolveApiBase } from './apiBase';
import type { ArtifactsResponse, DiagnosticsResponse, Job, SearchIndex, SetupCheckResponse } from './types';

// Resolved per call, never cached at module scope: a 'use client' module is
// also evaluated on the server during SSR, where window is undefined and the
// localhost fallback applies. Capturing that value in a module-level const
// leaks the server's answer into the browser bundle, which then calls
// localhost instead of the host the page was served from.
const apiBase = () => resolveApiBase();

export interface UploadOptions {
  /** Called as bytes reach the server. `pct` is 0-1, or null if the browser
   *  cannot determine the total (rare, but possible on some proxies). */
  onProgress?: (pct: number | null, loaded: number, total: number) => void;
  /** Lets the user abandon an upload that is going nowhere. */
  signal?: AbortSignal;
}

/**
 * Uploads a recording and returns its job reference.
 *
 * Deliberately XMLHttpRequest rather than fetch: fetch cannot report *upload*
 * progress at all. That gap was the whole reason a slow-but-healthy upload was
 * indistinguishable from a hung one — the UI could only show an indeterminate
 * spinner while a 70 MB file crossed a domestic uplink, which takes minutes.
 * Sending bytes is the one phase where a real percentage exists, so we show it.
 *
 * The request returns as soon as the server has the file and has created the
 * job. Transcription runs afterwards and is followed over SSE — the upload
 * request is never held open for the duration of processing.
 */
export function uploadJob(
  file: File,
  profile: string,
  timestamps: string,
  highlightConfidence: boolean,
  mode: string = 'balanced',
  opts: UploadOptions = {},
): Promise<{ job_id: string }> {
  const form = new FormData();
  form.append('file', file);
  form.append('profile', profile);
  form.append('timestamps', timestamps);
  form.append('highlight_confidence', String(highlightConfidence));
  form.append('mode', mode);

  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open('POST', `${apiBase()}/api/jobs`);
    xhr.responseType = 'text';

    xhr.upload.onprogress = (e) => {
      opts.onProgress?.(
        e.lengthComputable && e.total > 0 ? e.loaded / e.total : null,
        e.loaded,
        e.total,
      );
    };

    xhr.onload = () => {
      let parsed: unknown;
      try {
        parsed = JSON.parse(xhr.responseText);
      } catch {
        parsed = null;
      }
      if (xhr.status >= 200 && xhr.status < 300) {
        const jobId = (parsed as { job_id?: string } | null)?.job_id;
        if (!jobId) {
          reject(new Error('Upload finished but the server did not return a job reference.'));
          return;
        }
        resolve({ job_id: jobId });
        return;
      }
      // Prefer the server's own explanation; fall back to something the user
      // can actually act on rather than a bare status code.
      const detail = (parsed as { detail?: string } | null)?.detail;
      if (detail) {
        reject(new Error(detail));
      } else if (xhr.status === 413) {
        reject(new Error('That file is larger than this server accepts.'));
      } else if (xhr.status === 502 || xhr.status === 504) {
        reject(
          new Error(
            'Upload reached the web server, but it could not contact the processing service. The backend may still be starting up.',
          ),
        );
      } else {
        reject(new Error(`Upload failed (HTTP ${xhr.status}).`));
      }
    };

    xhr.onerror = () =>
      reject(
        new Error(
          'Upload could not reach the processing service. Check that the server is running and reachable.',
        ),
      );
    xhr.ontimeout = () => reject(new Error('The upload timed out before it finished sending.'));
    xhr.onabort = () => reject(new DOMException('Upload cancelled', 'AbortError'));

    if (opts.signal) {
      if (opts.signal.aborted) {
        reject(new DOMException('Upload cancelled', 'AbortError'));
        return;
      }
      opts.signal.addEventListener('abort', () => xhr.abort(), { once: true });
    }

    xhr.send(form);
  });
}

/**
 * Thrown when the API answers, but says this job does not exist.
 *
 * Distinct from a network failure on purpose: jobs live in memory, so every job
 * disappears when the server restarts. A caller that retries a 404 forever
 * leaves the page on a spinner with no explanation.
 */
export class JobNotFoundError extends Error {
  constructor(jobId: string) {
    super(`Job ${jobId} no longer exists`);
    this.name = 'JobNotFoundError';
  }
}

export async function getJob(jobId: string): Promise<Job> {
  const res = await fetch(`${apiBase()}/api/jobs/${jobId}`);
  if (res.status === 404) throw new JobNotFoundError(jobId);
  if (!res.ok) throw new Error(`Could not load job (HTTP ${res.status})`);
  return res.json();
}

export async function getArtifacts(jobId: string): Promise<ArtifactsResponse> {
  const res = await fetch(`${apiBase()}/api/jobs/${jobId}/artifacts`);
  if (!res.ok) throw new Error('Failed to list artifacts');
  return res.json();
}

export async function fetchArtifactText(jobId: string, filename: string): Promise<string> {
  const res = await fetch(`${apiBase()}/api/jobs/${jobId}/artifacts/${filename}`);
  if (!res.ok) throw new Error(`Failed to fetch ${filename}`);
  return res.text();
}

export async function fetchSearchIndex(jobId: string): Promise<SearchIndex> {
  const text = await fetchArtifactText(jobId, 'transcript.index.json');
  return JSON.parse(text) as SearchIndex;
}

export function getArtifactUrl(jobId: string, filename: string): string {
  return `${apiBase()}/api/jobs/${jobId}/artifacts/${filename}`;
}

export async function checkSetup(): Promise<SetupCheckResponse> {
  const res = await fetch(`${apiBase()}/api/setup/check`);
  if (!res.ok) throw new Error('Failed to check setup');
  return res.json();
}

export async function saveToken(token: string): Promise<{ saved: boolean; valid: boolean | null; error: string | null }> {
  const res = await fetch(`${apiBase()}/api/setup/token`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ token }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    return { saved: false, valid: null, error: err.detail ?? 'Failed to save token' };
  }
  return res.json();
}

export async function triggerModelDownload(): Promise<void> {
  await fetch(`${apiBase()}/api/setup/download-models`, { method: 'POST' });
}

export async function deleteJob(jobId: string): Promise<void> {
  await fetch(`${apiBase()}/api/jobs/${jobId}`, { method: 'DELETE' });
}

export async function fetchDiagnostics(jobId: string): Promise<DiagnosticsResponse> {
  const res = await fetch(`${apiBase()}/api/jobs/${jobId}/diagnostics`);
  if (!res.ok) throw new Error('Failed to fetch diagnostics');
  return res.json();
}
