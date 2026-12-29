import { useEffect, useMemo, useRef, useState } from "react";
import { ArrowRight, FileText, GitCompare, Maximize2, Minimize2, Plus, Search, X } from "lucide-react";
import { api } from "../api";
import { conceptType, isUserPaper, truncate } from "../labels";
import type { ComparePayload, DocumentSummary, XEdge, XNode } from "../types";
import { GraphCanvas, type GraphCanvasHandle, type Selection } from "./GraphCanvas";
import { RelationPanel } from "./ExplorePanels";
import { ConceptChip, EmptyState, ErrorBanner, RelationSentence, Section, Spinner } from "./ui";
import type { Navigate } from "../App";

const PAPER_TINTS = ["#2563eb", "#d97706", "#16a34a", "#9333ea", "#e11d48", "#0891b2", "#65a30d", "#7c3aed"];

export function CompareView({ initialDocIds, navigate }: { initialDocIds: string[]; navigate: Navigate }) {
  const [selected, setSelected] = useState<string[]>(initialDocIds);
  const [titles, setTitles] = useState<Record<string, string>>({});
  const [myPapers, setMyPapers] = useState<DocumentSummary[]>([]);
  const [query, setQuery] = useState("");
  const [hits, setHits] = useState<DocumentSummary[]>([]);
  const [data, setData] = useState<ComparePayload | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [relation, setRelation] = useState<XEdge | null>(null);
  const [graphFull, setGraphFull] = useState(false);
  const [allPairs, setAllPairs] = useState(false);
  const canvasRef = useRef<GraphCanvasHandle | null>(null);

  useEffect(() => {
    api
      .listDocuments({ split: "inference", limit: 100 })
      .then((res) => {
        setMyPapers(res.items);
        setTitles((t) => ({ ...t, ...Object.fromEntries(res.items.map((d) => [d.doc_id, d.title || d.source_doc_id])) }));
      })
      .catch(() => undefined);
  }, []);

  useEffect(() => {
    const q = query.trim();
    if (q.length < 2) {
      setHits([]);
      return;
    }
    const timer = window.setTimeout(() => {
      api
        .listDocuments({ q, limit: 12 })
        .then((res) => setHits(res.items))
        .catch(() => setHits([]));
    }, 250);
    return () => window.clearTimeout(timer);
  }, [query]);

  useEffect(() => {
    if (selected.length < 2) {
      setData(null);
      return;
    }
    let alive = true;
    setLoading(true);
    setError(null);
    api
      .compare(selected)
      .then((d) => {
        if (!alive) return;
        setData(d);
        setTitles((t) => ({ ...t, ...Object.fromEntries(d.papers.map((p) => [p.doc_id, p.title])) }));
      })
      .catch((e) => alive && setError(e instanceof Error ? e.message : "Comparison failed."))
      .finally(() => alive && setLoading(false));
    return () => {
      alive = false;
    };
  }, [selected]);

  function add(doc: { doc_id: string; title: string | null; source_doc_id?: string }) {
    setTitles((t) => ({ ...t, [doc.doc_id]: doc.title || doc.source_doc_id || doc.doc_id }));
    setSelected((s) => (s.includes(doc.doc_id) || s.length >= 8 ? s : [...s, doc.doc_id]));
    setQuery("");
  }

  const tint = useMemo(() => Object.fromEntries(selected.map((id, i) => [id, PAPER_TINTS[i % PAPER_TINTS.length]])), [selected]);
  const shortTitle = (id: string) => truncate(titles[id] ?? "Paper", 60);
  const semRange = useMemo<[number, number]>(() => {
    const values = (data?.similarity ?? []).map((s) => s.semantic);
    return values.length ? [Math.min(...values), Math.max(...values)] : [0, 1];
  }, [data]);
  const nodeLabels = useMemo(
    () => Object.fromEntries((data?.graph.nodes ?? []).map((n) => [n.id, n])) as Record<string, XNode>,
    [data]
  );

  function onSelect(sel: Selection) {
    if (!sel) return setRelation(null);
    if (sel.type === "edge") return setRelation(sel.edge);
    if (sel.node.kind === "concept") navigate({ page: "explore", focus: { kind: "concept", id: sel.node.id } });
    else navigate({ page: "papers", docId: sel.node.id });
  }

  return (
    <div className="compare">
      <div className="card compare-picker">
        <div className="compare-picker-head">
          <h2>
            <GitCompare size={18} /> Compare papers
          </h2>
          <p className="muted">
            Pick 2 to 8 papers to see the concepts they share, what they state about them, and how they cite each other.
          </p>
        </div>
        <div className="picked">
          {selected.map((id) => (
            <span key={id} className="picked-paper" style={{ borderColor: tint[id] }}>
              <span className="picked-dot" style={{ background: tint[id] }} />
              {shortTitle(id)}
              <button type="button" className="icon-btn" onClick={() => setSelected((s) => s.filter((x) => x !== id))} aria-label="Remove">
                <X size={13} />
              </button>
            </span>
          ))}
          <div className="search-box small picker-search">
            <Search size={15} />
            <input placeholder="Add a paper by title…" value={query} onChange={(e) => setQuery(e.target.value)} />
            {hits.length > 0 && (
              <div className="search-results">
                {hits.map((h) => (
                  <button key={h.doc_id} type="button" className="search-item" onMouseDown={() => add(h)}>
                    <FileText size={14} />
                    <span className="search-item-label">{h.title || h.source_doc_id}</span>
                    <span className="search-item-sub">{isUserPaper(h.split) ? "yours" : "SciERC"}</span>
                  </button>
                ))}
              </div>
            )}
          </div>
        </div>
        {myPapers.filter((p) => !selected.includes(p.doc_id)).length > 0 && (
          <div className="quick-add">
            <span className="muted">Your papers:</span>
            {myPapers
              .filter((p) => !selected.includes(p.doc_id))
              .map((p) => (
                <button key={p.doc_id} type="button" className="btn small" onClick={() => add(p)}>
                  <Plus size={12} /> {truncate(p.title || p.source_doc_id, 40)}
                </button>
              ))}
            {myPapers.length >= 2 && selected.length === 0 && (
              <button type="button" className="btn primary small" onClick={() => setSelected(myPapers.slice(0, 8).map((p) => p.doc_id))}>
                Compare all my papers
              </button>
            )}
          </div>
        )}
      </div>

      {error && <ErrorBanner message={error} />}
      {selected.length < 2 && (
        <EmptyState icon={<GitCompare size={28} />} title="Choose at least two papers">
          Add papers above. The comparison appears as soon as two are selected.
        </EmptyState>
      )}
      {loading && <Spinner label="Comparing…" />}

      {data && selected.length >= 2 && !loading && (
        <div className="compare-grid">
          <div className="compare-main">
            <Section title="At a glance">
              <div className="glance">
                <div className="glance-stat">
                  <span className="stat-value">{data.shared_concepts.length}</span>
                  <span className="stat-label">shared concepts</span>
                </div>
                <div className="glance-stat">
                  <span className="stat-value">{data.statements.filter((s) => (s.papers ?? 0) >= 2).length}</span>
                  <span className="stat-label">statements made by 2+ papers</span>
                </div>
                <div className="glance-stat">
                  <span className="stat-value">{data.citations.length}</span>
                  <span className="stat-label">direct citations</span>
                </div>
                <div className="glance-stat">
                  <span className="stat-value">{data.shared_references.length}</span>
                  <span className="stat-label">references in common</span>
                </div>
              </div>

              {data.similarity.length > 0 && (
                <table className="sim-table">
                  <thead>
                    <tr>
                      <th>Pair</th>
                      <th title="How close the papers are in meaning (SPECTER2 embeddings)">Topic similarity</th>
                      <th title="How much vocabulary they share (TF-IDF)">Shared vocabulary</th>
                    </tr>
                  </thead>
                  <tbody>
                    {[...data.similarity]
                      .sort((a, b) => b.semantic - a.semantic)
                      .slice(0, allPairs ? undefined : 6)
                      .map((s) => (
                        <tr key={`${s.a}-${s.b}`}>
                          <td>
                            <span className="pair">
                              <span className="picked-dot" style={{ background: tint[s.a] }} /> {truncate(titles[s.a] ?? "", 34)}
                              <ArrowRight size={12} />
                              <span className="picked-dot" style={{ background: tint[s.b] }} /> {truncate(titles[s.b] ?? "", 34)}
                            </span>
                          </td>
                          <td>
                            <Meter value={s.semantic} range={semRange} />
                          </td>
                          <td>
                            <Meter value={s.lexical} scale={0.5} />
                          </td>
                        </tr>
                      ))}
                  </tbody>
                </table>
              )}
              {data.similarity.length > 6 && (
                <button type="button" className="link" onClick={() => setAllPairs((v) => !v)}>
                  {allPairs ? "Show the closest pairs only" : `Show all ${data.similarity.length} pairs`}
                </button>
              )}
              {data.similarity.length > 0 && (
                <p className="muted small">
                  Topic similarity compares the papers' abstracts with SPECTER2; scientific papers all score high, so bars are scaled from the least to the most similar pair shown here.
                </p>
              )}

              {(data.citations.length > 0 || data.shared_authors.length > 0) && (
                <ul className="plain-list facts">
                  {data.citations.map((c) => (
                    <li key={`${c.from}-${c.to}`}>
                      <span className="picked-dot" style={{ background: tint[c.from] }} /> <strong>{shortTitle(c.from)}</strong> cites{" "}
                      <span className="picked-dot" style={{ background: tint[c.to] }} /> <strong>{shortTitle(c.to)}</strong>
                    </li>
                  ))}
                  {data.shared_authors.map((a) => (
                    <li key={a.name}>
                      <strong>{a.name}</strong> is an author of {a.papers.length} of these papers
                    </li>
                  ))}
                </ul>
              )}
            </Section>

            <Section title="Concepts they share">
              {data.shared_concepts.length === 0 ? (
                <p className="muted">These papers do not share any specific concept.</p>
              ) : (
                <table className="shared-table">
                  <thead>
                    <tr>
                      <th>Concept</th>
                      {data.papers.map((p) => (
                        <th key={p.doc_id} title={p.title}>
                          <span className="picked-dot" style={{ background: tint[p.doc_id] }} />
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {data.shared_concepts.slice(0, 30).map((c) => (
                      <tr key={c.id}>
                        <td>
                          <ConceptChip
                            label={c.label}
                            type={c.concept_type}
                            onClick={() => navigate({ page: "explore", focus: { kind: "concept", id: c.id } })}
                            title={`${conceptType(c.concept_type).name} · in ${c.global_papers} papers overall`}
                          />
                        </td>
                        {data.papers.map((p) => (
                          <td key={p.doc_id} className="presence">
                            {c.per_paper[p.doc_id] ? (
                              <span className="presence-dot" style={{ background: tint[p.doc_id] }} title={`${c.per_paper[p.doc_id]} mentions`}>
                                {c.per_paper[p.doc_id]}
                              </span>
                            ) : (
                              <span className="presence-none">·</span>
                            )}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              )}
            </Section>

            <Section title="What they state about shared concepts">
              {data.statements.length === 0 ? (
                <p className="muted">No relation involving the shared concepts passes the filters.</p>
              ) : (
                <ul className="relation-list">
                  {data.statements.slice(0, 25).map((s) => (
                    <li key={s.id}>
                      <RelationSentence
                        head={s.source_label}
                        headType={s.source_type}
                        tail={s.target_label}
                        tailType={s.target_type}
                        relation={s.relation ?? ""}
                        onHead={() => navigate({ page: "explore", focus: { kind: "concept", id: s.source } })}
                        onTail={() => navigate({ page: "explore", focus: { kind: "concept", id: s.target } })}
                      />
                      <span className="stated-by">
                        stated in
                        {(s.paper_ids ?? []).map((id) => (
                          <span key={id} className="picked-dot" style={{ background: tint[id] }} title={titles[id]} />
                        ))}
                        <button type="button" className="evidence-link" onClick={() => setRelation(s)}>
                          see evidence
                        </button>
                      </span>
                    </li>
                  ))}
                </ul>
              )}
            </Section>

            {data.shared_references.length > 0 && (
              <Section title="References they have in common">
                <ul className="ref-list">
                  {data.shared_references.map((r, i) => (
                    <li key={i}>
                      {r.title ?? "Untitled"} {r.year ? <span className="muted">({r.year})</span> : null}{" "}
                      {r.cited_by.map((id) => (
                        <span key={id} className="picked-dot" style={{ background: tint[id] }} title={titles[id]} />
                      ))}
                    </li>
                  ))}
                </ul>
              </Section>
            )}
          </div>

          <div className={`compare-side ${graphFull ? "fullscreen" : ""}`}>
            <div className="card compare-graph">
              <div className="canvas-header">
                <span className="crumb-title">Shared concepts map</span>
                <button type="button" className="btn small" onClick={() => setGraphFull((v) => !v)}>
                  {graphFull ? <Minimize2 size={14} /> : <Maximize2 size={14} />} {graphFull ? "Exit full screen" : "Full screen"}
                </button>
              </div>
              <div className="canvas-frame">
                <GraphCanvas ref={canvasRef} graph={data.graph} onSelect={onSelect} />
              </div>
              <p className="muted small">Papers are squares; dashed lines show which paper mentions a concept. Click a coloured link for its evidence.</p>
            </div>
            {relation && (
              <div className="card">
                <button type="button" className="icon-btn panel-close" onClick={() => setRelation(null)} aria-label="Close">
                  <X size={16} />
                </button>
                <RelationPanel
                  edge={relation}
                  labels={nodeLabels}
                  navigate={navigate}
                  onFocusConcept={(id) => navigate({ page: "explore", focus: { kind: "concept", id } })}
                  onOpenPaper={(id) => navigate({ page: "papers", docId: id })}
                />
              </div>
            )}
          </div>
        </div>
      )}
      {data && data.missing.length > 0 && <p className="muted">Some papers could not be found and were skipped.</p>}
    </div>
  );
}

function Meter({ value, scale = 1, range }: { value: number; scale?: number; range?: [number, number] }) {
  const width = range
    ? 12 + 88 * (range[1] > range[0] ? (value - range[0]) / (range[1] - range[0]) : 1)
    : Math.max(2, Math.min(100, (value / scale) * 100));
  return (
    <span className="meter" title={value.toFixed(3)}>
      <span className="meter-fill" style={{ width: `${width}%` }} />
      <span className="meter-text">{Math.round(value * 100)}%</span>
    </span>
  );
}
