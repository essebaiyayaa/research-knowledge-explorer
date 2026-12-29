import { useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  BookOpen,
  CheckCircle2,
  FileUp,
  GitCompare,
  Link2,
  Loader2,
  Network,
  Trash2,
  Upload,
  XCircle,
} from "lucide-react";
import { api } from "../api";
import { qualityFlag } from "../labels";
import type { IngestJob } from "../types";
import { ErrorBanner } from "./ui";
import type { Navigate } from "../App";

const MAX_BYTES = 20 * 1024 * 1024;
const MAX_FILES = 20;
const TERMINAL = new Set(["done", "failed"]);

// Order of the visible steps; "downloading" only for papers added by ID.
const STEPS: Array<{ code: string; label: string }> = [
  { code: "downloading", label: "Download" },
  { code: "parsing", label: "Read PDF" },
  { code: "entities", label: "Find terms" },
  { code: "relations", label: "Find relations" },
  { code: "enriching", label: "Authors & citations" },
  { code: "loading_graph", label: "Add to graph" },
  { code: "updating_recommender", label: "Index" },
];

// Progress at which each stage starts / ends, used to animate stages the server cannot measure.
const STAGE_RANGE: Record<string, [number, number]> = {
  queued: [0, 0],
  downloading: [2, 10],
  parsing: [10, 29],
  entities: [30, 55],
  relations: [55, 80],
  enriching: [82, 89],
  loading_graph: [90, 94],
  updating_recommender: [95, 99],
};

function looksLikeIdentifier(line: string): boolean {
  const t = line.trim();
  return (
    /^(arxiv:)?\d{4}\.\d{4,5}(v\d+)?$/i.test(t) ||
    /^(doi:)?10\.\d{4,9}\/\S+$/i.test(t) ||
    /^W\d+$/i.test(t) ||
    /^https?:\/\/\S+$/i.test(t) ||
    /^[a-z-]+(\.[A-Z]{2})?\/\d{7}$/.test(t)
  );
}

export function AddPapersView({
  navigate,
  openAlexConfigured,
  onPapersChanged,
}: {
  navigate: Navigate;
  openAlexConfigured: boolean;
  onPapersChanged: () => void;
}) {
  const fileInput = useRef<HTMLInputElement | null>(null);
  const [files, setFiles] = useState<File[]>([]);
  const [fileErrors, setFileErrors] = useState<string[]>([]);
  const [ids, setIds] = useState("");
  const [useOpenAlex, setUseOpenAlex] = useState(openAlexConfigured);
  const [jobs, setJobs] = useState<IngestJob[]>([]);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [dragging, setDragging] = useState(false);
  const doneCount = useRef(0);

  useEffect(() => setUseOpenAlex(openAlexConfigured), [openAlexConfigured]);

  // Poll the job list while something is running (and once on load, to show earlier jobs).
  useEffect(() => {
    let alive = true;
    let timer: number | undefined;
    const tick = async () => {
      try {
        const list = await api.listIngestJobs();
        if (!alive) return;
        setJobs(list);
        const done = list.filter((j) => j.status === "done").length;
        if (done !== doneCount.current) {
          doneCount.current = done;
          onPapersChanged();
        }
        const running = list.some((j) => !TERMINAL.has(j.status));
        timer = window.setTimeout(tick, running ? 1000 : 5000);
      } catch {
        timer = window.setTimeout(tick, 4000);
      }
    };
    void tick();
    return () => {
      alive = false;
      window.clearTimeout(timer);
    };
  }, [onPapersChanged]);

  function addFiles(list: FileList | File[] | null) {
    if (!list) return;
    const errors: string[] = [];
    const next = [...files];
    for (const file of Array.from(list)) {
      if (!file.name.toLowerCase().endsWith(".pdf")) errors.push(`“${file.name}” is not a PDF.`);
      else if (file.size > MAX_BYTES) errors.push(`“${file.name}” is larger than 20 MB.`);
      else if (file.size === 0) errors.push(`“${file.name}” is empty.`);
      else if (next.some((f) => f.name === file.name && f.size === file.size)) continue;
      else if (next.length >= MAX_FILES) errors.push(`At most ${MAX_FILES} files at a time.`);
      else next.push(file);
    }
    setFiles(next);
    setFileErrors(errors);
  }

  const idLines = ids
    .split(/[\n,;]+/)
    .map((l) => l.trim())
    .filter(Boolean);
  const badIds = idLines.filter((l) => !looksLikeIdentifier(l));

  async function submit() {
    setSubmitting(true);
    setError(null);
    try {
      const created: IngestJob[] = [];
      if (files.length) created.push(...(await api.ingestBatch(files, !useOpenAlex)));
      if (idLines.length) created.push(...(await api.ingestIdentifiers(idLines, !useOpenAlex)));
      setJobs((prev) => [...created, ...prev.filter((p) => !created.some((c) => c.job_id === p.job_id))]);
      setFiles([]);
      setIds("");
      setFileErrors([]);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not start the import.");
    } finally {
      setSubmitting(false);
    }
  }

  const total = files.length + idLines.length;
  const recentDone = jobs.filter((j) => j.status === "done" && j.doc_id);
  const running = jobs.filter((j) => !TERMINAL.has(j.status));

  return (
    <div className="add">
      <div className="add-grid">
        <div className="card">
          <h2>
            <FileUp size={18} /> Upload PDFs
          </h2>
          <p className="muted">Drop one or several scientific papers (English, up to 20 MB each).</p>
          <div
            className={`dropzone ${dragging ? "dragging" : ""}`}
            onClick={() => fileInput.current?.click()}
            onDragOver={(e) => {
              e.preventDefault();
              setDragging(true);
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragging(false);
              addFiles(e.dataTransfer.files);
            }}
            role="button"
            tabIndex={0}
          >
            <Upload size={28} />
            <strong>Drop PDFs here or click to choose</strong>
            <span className="muted">You can select several files at once</span>
            <input
              ref={fileInput}
              type="file"
              accept="application/pdf,.pdf"
              multiple
              hidden
              onChange={(e) => {
                addFiles(e.target.files);
                e.target.value = "";
              }}
            />
          </div>
          {fileErrors.map((m) => (
            <div key={m} className="field-error">
              {m}
            </div>
          ))}
          {files.length > 0 && (
            <ul className="file-list">
              {files.map((f) => (
                <li key={`${f.name}-${f.size}`}>
                  <span className="file-name">{f.name}</span>
                  <span className="muted">{(f.size / 1024 / 1024).toFixed(1)} MB</span>
                  <button type="button" className="icon-btn" onClick={() => setFiles((list) => list.filter((x) => x !== f))} aria-label="Remove">
                    <Trash2 size={14} />
                  </button>
                </li>
              ))}
            </ul>
          )}
        </div>

        <div className="card">
          <h2>
            <Link2 size={18} /> Add by identifier
          </h2>
          <p className="muted">
            One per line: an <strong>arXiv ID</strong> (2410.21155), a <strong>DOI</strong> (10.18653/v1/D18-1360), an{" "}
            <strong>OpenAlex ID</strong> (W2963718112) or a link. Only freely available PDFs can be downloaded.
          </p>
          <textarea
            className="textarea mono"
            rows={7}
            placeholder={"1903.10676\n10.18653/v1/D18-1360\nhttps://arxiv.org/abs/2001.08361"}
            value={ids}
            onChange={(e) => setIds(e.target.value)}
          />
          {badIds.length > 0 && (
            <div className="field-error">Not recognised: {badIds.slice(0, 3).join(", ")}{badIds.length > 3 ? "…" : ""}</div>
          )}
          {idLines.length > 0 && badIds.length === 0 && (
            <div className="field-ok">{idLines.length} paper{idLines.length === 1 ? "" : "s"} to look up</div>
          )}
        </div>
      </div>

      <div className="card submit-bar">
        <label className={`check-row ${openAlexConfigured ? "" : "disabled"}`} title={openAlexConfigured ? "" : "Add OPENALEX_API_KEY to the .env file to enable this."}>
          <input
            type="checkbox"
            checked={useOpenAlex}
            disabled={!openAlexConfigured}
            onChange={() => setUseOpenAlex((v) => !v)}
          />
          <span className="check-label">
            Look up authors, affiliations and citations on OpenAlex
            {!openAlexConfigured && <span className="muted"> (no OpenAlex API key configured; details come from the PDF only)</span>}
          </span>
        </label>
        <button
          type="button"
          className="btn primary large"
          disabled={total === 0 || badIds.length > 0 || submitting}
          onClick={() => void submit()}
        >
          {submitting ? <Loader2 size={16} className="spin" /> : <Upload size={16} />}
          {total === 0 ? "Add papers" : `Add ${total} paper${total === 1 ? "" : "s"}`}
        </button>
      </div>
      {error && <ErrorBanner message={error} />}

      {jobs.length > 0 && (
        <div className="card jobs">
          <div className="jobs-head">
            <h2>Import progress</h2>
            <span className="muted">
              {running.length > 0
                ? `${running.length} in progress · papers are processed one after another`
                : `${recentDone.length} added`}
            </span>
            {recentDone.length >= 2 && (
              <button
                type="button"
                className="btn small"
                onClick={() => navigate({ page: "compare", docIds: recentDone.slice(0, 8).map((j) => j.doc_id as string) })}
              >
                <GitCompare size={14} /> Compare the added papers
              </button>
            )}
          </div>
          <ul className="job-list">
            {jobs.map((job) => (
              <JobRow key={job.job_id} job={job} navigate={navigate} />
            ))}
          </ul>
        </div>
      )}
    </div>
  );
}

function JobRow({ job, navigate }: { job: IngestJob; navigate: Navigate }) {
  const stageStart = useRef<{ stage: string; at: number }>({ stage: job.status, at: Date.now() });
  const [, force] = useState(0);
  if (stageStart.current.stage !== job.status) stageStart.current = { stage: job.status, at: Date.now() };

  const running = !TERMINAL.has(job.status);
  // Re-render a few times per second so unmeasured stages creep forward smoothly.
  useEffect(() => {
    if (!running) return;
    const t = window.setInterval(() => force((x) => x + 1), 400);
    return () => window.clearInterval(t);
  }, [running]);

  const server = job.progress ?? 0;
  let shown = server;
  const range = STAGE_RANGE[job.status];
  if (running && range && (job.status === "parsing" || job.status === "enriching" || job.status === "loading_graph" || job.status === "updating_recommender" || (job.status === "downloading" && !job.detail))) {
    const elapsed = (Date.now() - stageStart.current.at) / 1000;
    const creep = range[0] + (range[1] - range[0]) * (1 - Math.exp(-elapsed / 12));
    shown = Math.max(server, Math.round(creep));
  }
  if (job.status === "done") shown = 100;

  const isId = job.source === "identifier";
  const steps = STEPS.filter((s) => isId || s.code !== "downloading");
  const currentIndex = steps.findIndex((s) => s.code === job.status);
  const name = job.title || job.filename;
  const failed = job.status === "failed";
  const counts = job.graph_counts;
  const flags = (job.quality_flags ?? []).map((f) => qualityFlag(f)).filter((f) => f.serious);

  return (
    <li className={`job ${job.status}`}>
      <div className="job-top">
        <span className="job-icon">
          {job.status === "done" ? (
            <CheckCircle2 size={18} className="ok" />
          ) : failed ? (
            <XCircle size={18} className="bad" />
          ) : (
            <Loader2 size={18} className="spin" />
          )}
        </span>
        <div className="job-name">
          <strong title={name}>{name}</strong>
          {job.title && job.title !== job.filename && <span className="muted"> · {job.filename}</span>}
        </div>
        <span className="job-percent">{failed ? "" : `${shown}%`}</span>
      </div>

      {!failed && (
        <div className={`progress ${running ? "active" : ""}`} role="progressbar" aria-valuenow={shown} aria-valuemin={0} aria-valuemax={100}>
          <div className="progress-fill" style={{ width: `${shown}%` }} />
        </div>
      )}

      {running && (
        <div className="job-status">
          <span className="job-stage">{job.status === "queued" ? "Waiting for the papers ahead" : job.stage_label}</span>
          {job.detail && <span className="muted"> · {job.detail}</span>}
        </div>
      )}
      {running && job.status !== "queued" && (
        <ol className="steps">
          {steps.map((s, i) => (
            <li key={s.code} className={i < currentIndex ? "past" : i === currentIndex ? "current" : ""}>
              {s.label}
            </li>
          ))}
        </ol>
      )}

      {failed && (
        <div className="job-error">
          <AlertTriangle size={15} /> {job.message}
        </div>
      )}

      {job.status === "done" && (
        <div className="job-done">
          {counts && (
            <span className="muted">
              {counts.sentences ?? 0} sentences · {counts.concepts ?? 0} concepts · {counts.relations ?? 0} relations
              {counts.persons ? ` · ${counts.persons} authors` : ""}
            </span>
          )}
          {flags.length > 0 && <span className="warn-text"> · {flags.map((f) => f.label).join(", ")}</span>}
          {job.doc_id && (
            <span className="job-actions">
              <button
                type="button"
                className="btn small primary"
                onClick={() => navigate({ page: "explore", focus: { kind: "paper", id: job.doc_id as string } })}
              >
                <Network size={13} /> Show in graph
              </button>
              <button type="button" className="btn small" onClick={() => navigate({ page: "papers", docId: job.doc_id })}>
                <BookOpen size={13} /> Details
              </button>
            </span>
          )}
        </div>
      )}
    </li>
  );
}
