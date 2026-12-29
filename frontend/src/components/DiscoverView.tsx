import { useEffect, useState } from "react";
import { BookOpen, ChevronDown, ChevronRight, FileText, GitCompare, Network, Search, Sparkles } from "lucide-react";
import { api } from "../api";
import { isUserPaper, sourceName, truncate } from "../labels";
import type { DocumentSummary, RecommendationItem } from "../types";
import { ConceptChip, EmptyState, ErrorBanner, Spinner } from "./ui";
import type { Navigate } from "../App";

type Mode = "paper" | "text";
type Strategy = "hybrid" | "specter2" | "tfidf" | "graph";

const STRATEGIES: Array<{ code: Strategy; name: string; hint: string }> = [
  { code: "hybrid", name: "Balanced", hint: "Combines meaning, shared words and shared concepts/citations." },
  { code: "specter2", name: "By meaning", hint: "SPECTER2 embeddings: papers about the same topic, even with different words." },
  { code: "tfidf", name: "By shared words", hint: "TF-IDF: papers using the same distinctive vocabulary." },
  { code: "graph", name: "By graph links", hint: "Shared concepts, relations, citations and authors in the knowledge graph." },
];

export function DiscoverView({
  initialDocId,
  initialQuery,
  navigate,
}: {
  initialDocId: string | null;
  initialQuery?: string;
  navigate: Navigate;
}) {
  const [mode, setMode] = useState<Mode>(initialQuery ? "text" : "paper");
  const [docId, setDocId] = useState<string | null>(initialDocId);
  const [docTitle, setDocTitle] = useState<string>("");
  const [myPapers, setMyPapers] = useState<DocumentSummary[]>([]);
  const [paperQuery, setPaperQuery] = useState("");
  const [paperHits, setPaperHits] = useState<DocumentSummary[]>([]);
  const [text, setText] = useState(initialQuery ?? "");
  const [strategy, setStrategy] = useState<Strategy>("hybrid");
  const [weights, setWeights] = useState({ tfidf: 0.2, specter2: 0.5, graph: 0.3 });
  const [advanced, setAdvanced] = useState(false);
  const [onlyTitled, setOnlyTitled] = useState(false);
  const [results, setResults] = useState<RecommendationItem[] | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api
      .listDocuments({ split: "inference", limit: 100 })
      .then((res) => {
        setMyPapers(res.items);
        if (!docId && res.items[0] && !initialQuery) setDocId(res.items[0].doc_id);
      })
      .catch(() => undefined);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    if (!docId) return;
    api
      .getDocument(docId)
      .then((d) => setDocTitle(d.title || d.source_doc_id))
      .catch(() => setDocTitle(""));
  }, [docId]);

  useEffect(() => {
    const q = paperQuery.trim();
    if (q.length < 2) {
      setPaperHits([]);
      return;
    }
    const t = window.setTimeout(() => {
      api
        .listDocuments({ q, limit: 10 })
        .then((r) => setPaperHits(r.items))
        .catch(() => setPaperHits([]));
    }, 250);
    return () => window.clearTimeout(t);
  }, [paperQuery]);

  async function run() {
    setLoading(true);
    setError(null);
    try {
      const common = { mode: strategy, onlyWithTitle: onlyTitled };
      const res =
        mode === "paper" && docId
          ? await api.recommendForDocument({
              docId,
              k: 10,
              mode: common.mode,
              wTfidf: weights.tfidf,
              wSpecter2: weights.specter2,
              wGraph: weights.graph,
              onlyWithTitle: common.onlyWithTitle,
            })
          : await api.recommendForQuery({
              query: text.trim(),
              k: 10,
              mode: common.mode,
              w_tfidf: weights.tfidf,
              w_specter2: weights.specter2,
              w_graph: weights.graph,
              only_with_title: common.onlyWithTitle,
            });
      setResults(res.items);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not get recommendations.");
    } finally {
      setLoading(false);
    }
  }

  // Re-run automatically when the source paper or the strategy changes.
  useEffect(() => {
    if (mode === "paper" && docId) void run();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [docId, strategy, onlyTitled, mode]);

  const canRun = mode === "paper" ? Boolean(docId) : text.trim().length > 3;

  return (
    <div className="discover">
      <div className="card discover-form">
        <h2>
          <Sparkles size={18} /> Discover related papers
        </h2>
        <div className="segmented">
          <button type="button" className={mode === "paper" ? "active" : ""} onClick={() => setMode("paper")}>
            Similar to a paper
          </button>
          <button type="button" className={mode === "text" ? "active" : ""} onClick={() => setMode("text")}>
            From a description
          </button>
        </div>

        {mode === "paper" ? (
          <div className="stack">
            {docId && (
              <div className="source-paper">
                <FileText size={15} /> <strong>{docTitle || "Selected paper"}</strong>
              </div>
            )}
            {myPapers.length > 0 && (
              <div className="quick-add">
                <span className="muted">Your papers:</span>
                {myPapers.map((p) => (
                  <button
                    key={p.doc_id}
                    type="button"
                    className={`btn small ${p.doc_id === docId ? "active" : ""}`}
                    onClick={() => setDocId(p.doc_id)}
                  >
                    {truncate(p.title || p.source_doc_id, 38)}
                  </button>
                ))}
              </div>
            )}
            <div className="search-box small picker-search">
              <Search size={15} />
              <input placeholder="…or search any paper by title" value={paperQuery} onChange={(e) => setPaperQuery(e.target.value)} />
              {paperHits.length > 0 && (
                <div className="search-results">
                  {paperHits.map((h) => (
                    <button
                      key={h.doc_id}
                      type="button"
                      className="search-item"
                      onMouseDown={() => {
                        setDocId(h.doc_id);
                        setPaperQuery("");
                      }}
                    >
                      <FileText size={14} />
                      <span className="search-item-label">{h.title || h.source_doc_id}</span>
                      <span className="search-item-sub">{isUserPaper(h.split) ? "yours" : "SciERC"}</span>
                    </button>
                  ))}
                </div>
              )}
            </div>
          </div>
        ) : (
          <div className="stack">
            <textarea
              className="textarea"
              rows={3}
              placeholder="Describe a topic in English, e.g. “scientific knowledge graph construction with transformers”"
              value={text}
              onChange={(e) => setText(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && (e.metaKey || e.ctrlKey) && canRun) void run();
              }}
            />
            <div>
              <button type="button" className="btn primary" disabled={!canRun || loading} onClick={() => void run()}>
                <Sparkles size={15} /> Find papers
              </button>
            </div>
          </div>
        )}

        <div className="strategy-row">
          <span className="muted">Rank by:</span>
          <div className="segmented small">
            {STRATEGIES.map((s) => (
              <button key={s.code} type="button" className={strategy === s.code ? "active" : ""} title={s.hint} onClick={() => setStrategy(s.code)}>
                {s.name}
              </button>
            ))}
          </div>
          <label className="check-row inline">
            <input type="checkbox" checked={onlyTitled} onChange={() => setOnlyTitled((v) => !v)} />
            <span className="check-label">Only full papers (hide untitled SciERC abstracts)</span>
          </label>
        </div>

        {strategy === "hybrid" && (
          <button type="button" className="link" onClick={() => setAdvanced((v) => !v)}>
            {advanced ? <ChevronDown size={14} /> : <ChevronRight size={14} />} Adjust the balance
          </button>
        )}
        {advanced && strategy === "hybrid" && (
          <div className="weights">
            {(
              [
                ["specter2", "Meaning"],
                ["tfidf", "Shared words"],
                ["graph", "Graph links"],
              ] as const
            ).map(([key, name]) => (
              <label key={key} className="weight">
                <span>
                  {name}: {Math.round(weights[key] * 100)}%
                </span>
                <input
                  type="range"
                  min={0}
                  max={1}
                  step={0.05}
                  value={weights[key]}
                  onChange={(e) => setWeights((w) => ({ ...w, [key]: Number(e.target.value) }))}
                  onMouseUp={() => canRun && void run()}
                  onTouchEnd={() => canRun && void run()}
                />
              </label>
            ))}
          </div>
        )}
      </div>

      {error && <ErrorBanner message={error} onRetry={() => void run()} />}
      {loading && <Spinner label="Finding related papers…" />}
      {!loading && results && results.length === 0 && <EmptyState title="No related papers found" />}
      {!loading && results && results.length > 0 && (
        <ol className="rec-list">
          {results.map((item, i) => (
            <RecommendationCard key={item.doc_id} rank={i + 1} item={item} navigate={navigate} sourceDocId={mode === "paper" ? docId : null} />
          ))}
        </ol>
      )}
    </div>
  );
}

function RecommendationCard({
  item,
  rank,
  navigate,
  sourceDocId,
}: {
  item: RecommendationItem;
  rank: number;
  navigate: Navigate;
  sourceDocId: string | null;
}) {
  const [open, setOpen] = useState(rank <= 3);
  const ex = item.explanation;
  const bars = [
    { name: "Meaning", value: item.scores.specter2_norm },
    { name: "Shared words", value: item.scores.tfidf_norm },
    { name: "Graph links", value: item.scores.graph_norm },
  ];
  const reasons: string[] = [];
  if (ex.citation_link === "direct_citing") reasons.push("The source paper cites this one");
  else if (ex.citation_link === "direct_cited") reasons.push("This paper cites the source paper");
  if (ex.shared_citations_count > 0) reasons.push(`${ex.shared_citations_count} reference${ex.shared_citations_count === 1 ? "" : "s"} in common`);
  if (ex.shared_authors.length > 0) reasons.push(`Shared author${ex.shared_authors.length === 1 ? "" : "s"}: ${ex.shared_authors.map((a) => a.name).join(", ")}`);
  return (
    <li className="card rec-card">
      <div className="rec-head">
        <span className="rec-rank">{rank}</span>
        <div className="rec-title-block">
          <button type="button" className="rec-title" onClick={() => navigate({ page: "papers", docId: item.doc_id })}>
            {item.title || item.source_doc_id}
          </button>
          <div className="rec-meta">
            {sourceName(item.split)}
            {item.year ? ` · ${item.year}` : ""}
          </div>
        </div>
        <div className="rec-score" title="Overall match (relative to the other results)">
          <span className="meter">
            <span className="meter-fill" style={{ width: `${Math.round(Math.min(1, item.score) * 100)}%` }} />
          </span>
          <span className="rec-score-text">{Math.round(Math.min(1, item.score) * 100)}% match</span>
        </div>
      </div>

      <button type="button" className="link" onClick={() => setOpen((v) => !v)}>
        {open ? <ChevronDown size={14} /> : <ChevronRight size={14} />} Why is it recommended?
      </button>
      {open && (
        <div className="rec-why">
          <div className="why-bars">
            {bars.map((b) => (
              <div key={b.name} className="why-bar">
                <span>{b.name}</span>
                <span className="meter small">
                  <span className="meter-fill" style={{ width: `${Math.round(b.value * 100)}%` }} />
                </span>
              </div>
            ))}
          </div>
          {reasons.length > 0 && (
            <ul className="plain-list reasons">
              {reasons.map((r) => (
                <li key={r}>{r}</li>
              ))}
            </ul>
          )}
          {ex.shared_concepts.length > 0 && (
            <div className="why-row">
              <span className="muted">Shared concepts:</span>
              <div className="chip-row">
                {ex.shared_concepts.slice(0, 8).map((c) => (
                  <ConceptChip
                    key={c.canonical_id}
                    label={c.name}
                    type={c.graph_type}
                    onClick={() => navigate({ page: "explore", focus: { kind: "concept", id: c.canonical_id } })}
                  />
                ))}
              </div>
            </div>
          )}
          {ex.top_tfidf_terms.length > 0 && (
            <div className="why-row">
              <span className="muted">Common keywords:</span>
              <span>{ex.top_tfidf_terms.slice(0, 8).map((t) => t.term).join(", ")}</span>
            </div>
          )}
        </div>
      )}

      <div className="rec-actions">
        <button type="button" className="btn small" onClick={() => navigate({ page: "papers", docId: item.doc_id })}>
          <BookOpen size={13} /> Details
        </button>
        <button type="button" className="btn small" onClick={() => navigate({ page: "explore", focus: { kind: "paper", id: item.doc_id } })}>
          <Network size={13} /> Show in graph
        </button>
        {sourceDocId && (
          <button type="button" className="btn small" onClick={() => navigate({ page: "compare", docIds: [sourceDocId, item.doc_id] })}>
            <GitCompare size={13} /> Compare with source
          </button>
        )}
      </div>
    </li>
  );
}
