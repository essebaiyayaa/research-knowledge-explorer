import { useEffect, useState } from "react";
import { AlertTriangle, BookOpen, CheckCircle2, GitCompare, Info, Network, Plus, Search, Sparkles } from "lucide-react";
import { api } from "../api";
import { isUserPaper, qualityFlag, sourceName } from "../labels";
import type { DocumentDetail, DocumentSummary } from "../types";
import { KeyConcepts, PaperByline, PaperRelations } from "./ExplorePanels";
import { EmptyState, ErrorBanner, Section, Spinner } from "./ui";
import type { Navigate } from "../App";

const PAGE_SIZE = 30;

type Library = "mine" | "benchmark";

export function PapersView({ initialDocId, navigate }: { initialDocId: string | null; navigate: Navigate }) {
  const [library, setLibrary] = useState<Library>("mine");
  const [query, setQuery] = useState("");
  const [items, setItems] = useState<DocumentSummary[]>([]);
  const [total, setTotal] = useState(0);
  const [offset, setOffset] = useState(0);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [selectedId, setSelectedId] = useState<string | null>(initialDocId);
  const [checked, setChecked] = useState<Set<string>>(new Set());

  // Open the library that contains the requested paper.
  useEffect(() => {
    if (!initialDocId) return;
    api
      .getDocument(initialDocId)
      .then((d) => setLibrary(isUserPaper(d.split) ? "mine" : "benchmark"))
      .catch(() => undefined);
  }, [initialDocId]);

  useEffect(() => {
    let alive = true;
    const timer = window.setTimeout(async () => {
      setLoading(true);
      setError(null);
      try {
        const splits = library === "mine" ? ["inference"] : [undefined];
        const res = await api.listDocuments({
          split: splits[0],
          q: query.trim() || undefined,
          limit: library === "mine" ? 200 : PAGE_SIZE,
          offset: library === "mine" ? 0 : offset,
        });
        if (!alive) return;
        const list = library === "mine" ? res.items : res.items.filter((d) => !isUserPaper(d.split));
        setItems(list);
        setTotal(library === "mine" ? res.total : res.total);
        if (!selectedId && list.length && library === "mine") setSelectedId(list[0].doc_id);
      } catch (err) {
        if (alive) setError(err instanceof Error ? err.message : "Could not load papers.");
      } finally {
        if (alive) setLoading(false);
      }
    }, 200);
    return () => {
      alive = false;
      window.clearTimeout(timer);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [library, query, offset]);

  function toggleCheck(docId: string) {
    setChecked((prev) => {
      const next = new Set(prev);
      if (next.has(docId)) next.delete(docId);
      else if (next.size < 8) next.add(docId);
      return next;
    });
  }

  return (
    <div className="papers">
      <aside className="papers-list card">
        <div className="segmented full">
          <button
            type="button"
            className={library === "mine" ? "active" : ""}
            onClick={() => {
              setLibrary("mine");
              setOffset(0);
            }}
          >
            My papers
          </button>
          <button
            type="button"
            className={library === "benchmark" ? "active" : ""}
            onClick={() => {
              setLibrary("benchmark");
              setOffset(0);
            }}
            title="500 abstracts annotated by humans in the SciERC benchmark"
          >
            SciERC abstracts
          </button>
        </div>
        <div className="search-box small">
          <Search size={15} />
          <input
            placeholder={library === "mine" ? "Filter by title…" : "Search abstracts by ID or title…"}
            value={query}
            onChange={(e) => {
              setQuery(e.target.value);
              setOffset(0);
            }}
          />
        </div>

        {checked.size > 0 && (
          <div className="compare-tray">
            <span>
              {checked.size} selected{checked.size === 1 ? " (pick at least 2)" : ""}
            </span>
            <button
              type="button"
              className="btn primary small"
              disabled={checked.size < 2}
              onClick={() => navigate({ page: "compare", docIds: [...checked] })}
            >
              <GitCompare size={14} /> Compare
            </button>
            <button type="button" className="link" onClick={() => setChecked(new Set())}>
              Clear
            </button>
          </div>
        )}

        {error && <ErrorBanner message={error} />}
        {loading && items.length === 0 && <Spinner label="Loading…" />}
        {!loading && items.length === 0 && library === "mine" && (
          <EmptyState title="No papers yet" icon={<BookOpen size={26} />}
            action={
              <button type="button" className="btn primary" onClick={() => navigate({ page: "add" })}>
                <Plus size={15} /> Add papers
              </button>
            }
          >
            Upload PDFs or paste arXiv IDs / DOIs to build your library.
          </EmptyState>
        )}

        <ul className="paper-items">
          {items.map((d) => (
            <li key={d.doc_id} className={`paper-item ${selectedId === d.doc_id ? "selected" : ""}`}>
              <input
                type="checkbox"
                checked={checked.has(d.doc_id)}
                onChange={() => toggleCheck(d.doc_id)}
                title="Select to compare"
                aria-label="Select to compare"
              />
              <button type="button" className="paper-item-main" onClick={() => setSelectedId(d.doc_id)}>
                <span className="paper-item-title">{d.title || d.source_doc_id}</span>
                <span className="paper-item-meta">
                  {d.year ? `${d.year} · ` : ""}
                  {d.entity_count} terms · {d.relation_count} relations
                </span>
              </button>
            </li>
          ))}
        </ul>

        {library === "benchmark" && total > PAGE_SIZE && (
          <div className="pager">
            <button type="button" className="btn small" disabled={offset === 0} onClick={() => setOffset((o) => Math.max(0, o - PAGE_SIZE))}>
              Previous
            </button>
            <span>
              {offset + 1}–{Math.min(offset + PAGE_SIZE, total)} of {total}
            </span>
            <button type="button" className="btn small" disabled={offset + PAGE_SIZE >= total} onClick={() => setOffset((o) => o + PAGE_SIZE)}>
              Next
            </button>
          </div>
        )}
      </aside>

      <section className="paper-detail card">
        {selectedId ? (
          <PaperDetail key={selectedId} docId={selectedId} navigate={navigate} />
        ) : (
          <EmptyState title="Select a paper" icon={<BookOpen size={26} />}>
            Pick a paper on the left to see its concepts, relations, authors and references.
          </EmptyState>
        )}
      </section>
    </div>
  );
}

function PaperDetail({ docId, navigate }: { docId: string; navigate: Navigate }) {
  const [doc, setDoc] = useState<DocumentDetail | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api
      .getDocument(docId)
      .then(setDoc)
      .catch((e) => setError(e instanceof Error ? e.message : "Could not load this paper."));
  }, [docId]);

  if (error) return <ErrorBanner message={error} />;
  if (!doc) return <Spinner label="Loading paper…" />;

  const flags = doc.quality_flags.map((f) => ({ code: f, ...qualityFlag(f) }));
  const matched = doc.status === "done";
  const focusConcept = (id: string) => navigate({ page: "explore", focus: { kind: "concept", id } });

  return (
    <div className="detail">
      <div className="panel-kicker">{sourceName(doc.split)}</div>
      <h1 className="detail-title">{doc.title || doc.source_doc_id}</h1>
      <PaperByline doc={doc} />

      <div className="panel-actions">
        <button type="button" className="btn primary" onClick={() => navigate({ page: "explore", focus: { kind: "paper", id: doc.doc_id } })}>
          <Network size={15} /> Show in graph
        </button>
        <button type="button" className="btn" onClick={() => navigate({ page: "discover", docId: doc.doc_id })}>
          <Sparkles size={15} /> Similar papers
        </button>
        <button type="button" className="btn" onClick={() => navigate({ page: "compare", docIds: [doc.doc_id] })}>
          <GitCompare size={15} /> Compare with…
        </button>
      </div>

      <div className="stat-row">
        <div className="stat">
          <span className="stat-value">{doc.sentence_count}</span>
          <span className="stat-label">sentences read</span>
        </div>
        <div className="stat">
          <span className="stat-value">{doc.concepts.length}</span>
          <span className="stat-label">concepts</span>
        </div>
        <div className="stat">
          <span className="stat-value">{doc.relation_count}</span>
          <span className="stat-label">relations</span>
        </div>
        <div className="stat">
          <span className="stat-value">{doc.citations.length || doc.grobid_reference_count || 0}</span>
          <span className="stat-label">references</span>
        </div>
      </div>

      {isUserPaper(doc.split) && (
        <div className={`notice ${matched ? "ok" : "info"}`}>
          {matched ? <CheckCircle2 size={16} /> : <Info size={16} />}
          <span>
            {matched
              ? "Matched on OpenAlex: authors, affiliations and references come from OpenAlex."
              : "Not matched on OpenAlex: details come from the PDF only."}
          </span>
        </div>
      )}
      {flags.some((f) => f.serious) && (
        <div className="notice warn">
          <AlertTriangle size={16} />
          <div>
            <strong>Reading notes</strong>
            <ul>
              {flags
                .filter((f) => f.serious)
                .map((f) => (
                  <li key={f.code} title={f.detail}>
                    {f.label}: {f.detail}
                  </li>
                ))}
            </ul>
          </div>
        </div>
      )}

      <KeyConcepts doc={doc} onFocusConcept={focusConcept} perType={14} />

      <Section title="What the paper states">
        <PaperRelations doc={doc} onFocusConcept={focusConcept} />
      </Section>

      {doc.authors.length > 0 && (
        <Section title="Authors">
          <ul className="author-list">
            {doc.authors.map((a) => (
              <li key={a.person_id}>
                <strong>{a.name}</strong>
                {a.organizations.length > 0 && <span className="muted"> · {a.organizations.map((o) => o.name).join(", ")}</span>}
              </li>
            ))}
          </ul>
        </Section>
      )}

      {doc.citations.length > 0 && (
        <Section title={`References found on OpenAlex (${doc.citations.length})`}>
          <ul className="ref-list">
            {doc.citations.slice(0, 15).map((c) => (
              <li key={c.doc_id}>
                {c.title ?? "Untitled reference"}
                {c.year ? <span className="muted"> ({c.year})</span> : null}
              </li>
            ))}
          </ul>
        </Section>
      )}
    </div>
  );
}
