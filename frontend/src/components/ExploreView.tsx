import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  ArrowLeft,
  Eye,
  EyeOff,
  FileText,
  Filter,
  Maximize2,
  Minimize2,
  Minus,
  Network,
  Plus,
  RefreshCw,
  Search,
  Shuffle,
  Sparkles,
  User,
  X,
} from "lucide-react";
import { api } from "../api";
import {
  CONCEPT_TYPES,
  DEFAULT_RELATIONS,
  KEY_RELATIONS,
  RELATIONS,
  SCOPES,
  type Scope,
  conceptType,
} from "../labels";
import type { ExploreSearch, XEdge, XGraph, XNode } from "../types";
import { GraphCanvas, type GraphCanvasHandle, type Selection } from "./GraphCanvas";
import { ConceptPanel, PaperPanel, RelationPanel } from "./ExplorePanels";
import { EmptyState, ErrorBanner, Spinner, TypeDot } from "./ui";
import type { Navigate } from "../App";

export type ExploreFocus = { kind: "concept"; id: string } | { kind: "paper"; id: string } | null;

interface ExploreViewProps {
  focus: ExploreFocus;
  navigate: Navigate;
  hasUserPapers: boolean;
}

interface HistoryEntry {
  title: string;
  graph: XGraph;
}

function mergeGraphs(a: XGraph, b: XGraph): XGraph {
  const nodes = new Map(a.nodes.map((n) => [n.id, n]));
  for (const n of b.nodes) if (!nodes.has(n.id)) nodes.set(n.id, n);
  const edges = new Map(a.edges.map((e) => [e.id, e]));
  for (const e of b.edges) if (!edges.has(e.id)) edges.set(e.id, e);
  return { ...a, nodes: [...nodes.values()], edges: [...edges.values()] };
}

function strength(e: XEdge): number {
  return (e.papers ?? 1) * 10 + (e.count ?? 1) + (e.best_score ?? 0.5);
}

export function ExploreView({ focus, navigate, hasUserPapers }: ExploreViewProps) {
  const canvasRef = useRef<GraphCanvasHandle | null>(null);
  const [scope, setScope] = useState<Scope>(hasUserPapers ? "uploaded" : "benchmark");
  const [relations, setRelations] = useState<Set<string>>(new Set(DEFAULT_RELATIONS));
  const [types, setTypes] = useState<Set<string>>(new Set(CONCEPT_TYPES.map((t) => t.code)));
  const [minScore, setMinScore] = useState(0.5);
  const [maxConcepts, setMaxConcepts] = useState(40);
  const [linkLimit, setLinkLimit] = useState(60);
  const [showPapers, setShowPapers] = useState(true);
  const [edgeLabels, setEdgeLabels] = useState(false);

  const [graph, setGraph] = useState<XGraph>({ nodes: [], edges: [] });
  const [title, setTitle] = useState("Overview");
  const [history, setHistory] = useState<HistoryEntry[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [selection, setSelection] = useState<Selection>(null);
  const [fullscreen, setFullscreen] = useState(false);
  const [filtersOpen, setFiltersOpen] = useState(true);
  const [legendOpen, setLegendOpen] = useState(true);

  const [query, setQuery] = useState("");
  const [results, setResults] = useState<ExploreSearch | null>(null);
  const [searchOpen, setSearchOpen] = useState(false);

  const includeConjunction = relations.has("CONJUNCTION");

  const loadOverview = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await api.exploreOverview({
        scope,
        maxConcepts,
        minScore,
        relations: [...relations],
        includeConjunction,
        conceptTypes: types.size === CONCEPT_TYPES.length ? undefined : [...types],
      });
      setGraph(data);
      setTitle(SCOPES.find((s) => s.code === scope)?.name ?? "Overview");
      setHistory([]);
      setSelection(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not load the graph.");
    } finally {
      setLoading(false);
    }
  }, [scope, maxConcepts, minScore, relations, includeConjunction, types]);

  // Overview reloads when the scope or server-side filters change (unless we are focused on something).
  useEffect(() => {
    if (!focus) void loadOverview();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [scope, maxConcepts, minScore, includeConjunction, types]);

  const focusConcept = useCallback(
    async (id: string, push = true) => {
      setLoading(true);
      setError(null);
      try {
        const detail = await api.exploreConcept(id, { scope: "all", minScore, includeConjunction });
        if (push) setHistory((h) => [...h, { title, graph }]);
        setGraph(detail.graph);
        setTitle(detail.concept.label);
        setSelection({ type: "node", node: detail.concept });
      } catch (err) {
        setError(err instanceof Error ? err.message : "Could not load this concept.");
      } finally {
        setLoading(false);
      }
    },
    [minScore, includeConjunction, title, graph]
  );

  const focusPaper = useCallback(
    async (docId: string, push = true) => {
      setLoading(true);
      setError(null);
      try {
        const data = await api.explorePaper(docId, { minScore, includeConjunction });
        if (push) setHistory((h) => [...h, { title, graph }]);
        setGraph(data);
        const paper = data.nodes.find((n) => n.id === docId);
        setTitle(paper?.label ?? "Paper");
        if (paper) setSelection({ type: "node", node: paper });
      } catch (err) {
        setError(err instanceof Error ? err.message : "Could not load this paper.");
      } finally {
        setLoading(false);
      }
    },
    [minScore, includeConjunction, title, graph]
  );

  // Focus requested from another page (e.g. "Show in graph").
  useEffect(() => {
    if (!focus) return;
    if (focus.kind === "concept") void focusConcept(focus.id, false);
    else void focusPaper(focus.id, false);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [focus]);

  async function expand(node: XNode) {
    setLoading(true);
    try {
      const more =
        node.kind === "concept"
          ? (await api.exploreConcept(node.id, { scope: "all", minScore, includeConjunction })).graph
          : await api.explorePaper(node.id, { minScore, includeConjunction });
      setGraph((g) => mergeGraphs(g, more));
      setLinkLimit((l) => Math.max(l, 80));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not expand this node.");
    } finally {
      setLoading(false);
    }
  }

  function goBack() {
    const last = history[history.length - 1];
    if (!last) return;
    setHistory((h) => h.slice(0, -1));
    setGraph(last.graph);
    setTitle(last.title);
    setSelection(null);
  }

  // Search with a small debounce.
  useEffect(() => {
    const q = query.trim();
    if (q.length < 2) {
      setResults(null);
      return;
    }
    const timer = window.setTimeout(async () => {
      try {
        setResults(await api.exploreSearch(q));
        setSearchOpen(true);
      } catch {
        setResults(null);
      }
    }, 250);
    return () => window.clearTimeout(timer);
  }, [query]);

  // Esc leaves full screen.
  useEffect(() => {
    if (!fullscreen) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setFullscreen(false);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [fullscreen]);

  // Client-side filtering: relation types, concept types, strongest N links, paper nodes.
  const view = useMemo(() => {
    const nodeById = new Map(graph.nodes.map((n) => [n.id, n]));
    const typeOk = (id: string) => {
      const n = nodeById.get(id);
      return !n || n.kind === "paper" || types.has(n.concept_type ?? "OtherTerm");
    };
    const relationEdges = graph.edges
      .filter((e) => e.kind === "relation" && relations.has(e.relation ?? "") && typeOk(e.source) && typeOk(e.target))
      .filter((e) => e.best_score === null || e.best_score === undefined || e.best_score >= minScore)
      .sort((a, b) => strength(b) - strength(a));
    const shownRelations = relationEdges.slice(0, linkLimit);
    const otherEdges = graph.edges.filter(
      (e) => (e.kind === "mention" && showPapers && typeOk(e.target)) || e.kind === "citation"
    );
    const edges = [...shownRelations, ...otherEdges];
    const used = new Set<string>();
    for (const e of shownRelations) {
      used.add(e.source);
      used.add(e.target);
    }
    // Papers stay if they are linked to a visible concept; concepts stay if they have a visible relation
    // (or are the focused node).
    const center = graph.center_id ?? null;
    const visibleConcepts = new Set([...used, ...(center ? [center] : [])]);
    const mentionEdges = otherEdges.filter((e) => e.kind !== "mention" || visibleConcepts.has(e.target));
    for (const e of mentionEdges) {
      used.add(e.source);
      used.add(e.target);
    }
    const nodes = graph.nodes.filter((n) => used.has(n.id) || n.id === center);
    const nodeIds = new Set(nodes.map((n) => n.id));
    return {
      graph: {
        ...graph,
        nodes,
        edges: [...shownRelations, ...mentionEdges].filter((e) => nodeIds.has(e.source) && nodeIds.has(e.target)),
      } as XGraph,
      totalRelations: relationEdges.length,
      shownRelations: shownRelations.length,
      edges,
    };
  }, [graph, relations, types, linkLimit, showPapers, minScore]);

  const relationCounts = useMemo(() => {
    const counts: Record<string, number> = {};
    for (const e of graph.edges) if (e.kind === "relation") counts[e.relation ?? ""] = (counts[e.relation ?? ""] ?? 0) + 1;
    return counts;
  }, [graph]);

  function toggle(set: Set<string>, value: string, setter: (s: Set<string>) => void) {
    const next = new Set(set);
    if (next.has(value)) next.delete(value);
    else next.add(value);
    setter(next);
  }

  const selectedId = selection?.type === "node" ? selection.node.id : selection?.type === "edge" ? selection.edge.id : null;
  const conceptCount = view.graph.nodes.filter((n) => n.kind === "concept").length;
  const paperCount = view.graph.nodes.filter((n) => n.kind === "paper").length;

  return (
    <div className={`explore ${fullscreen ? "fullscreen" : ""}`}>
      {/* ---------- Top bar: scope, search, view actions ---------- */}
      <div className="explore-bar">
        <div className="segmented" role="tablist" aria-label="Which papers to explore">
          {SCOPES.map((s) => (
            <button
              key={s.code}
              type="button"
              className={scope === s.code && history.length === 0 && !focus ? "active" : scope === s.code ? "active soft" : ""}
              title={s.description}
              onClick={() => {
                setScope(s.code);
                if (s.code === scope) void loadOverview();
              }}
            >
              {s.name}
            </button>
          ))}
        </div>

        <div className="search-box">
          <Search size={16} />
          <input
            placeholder="Search a concept, paper or author…"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onFocus={() => results && setSearchOpen(true)}
            onBlur={() => window.setTimeout(() => setSearchOpen(false), 180)}
          />
          {query && (
            <button type="button" className="icon-btn" onClick={() => setQuery("")} aria-label="Clear search">
              <X size={14} />
            </button>
          )}
          {searchOpen && results && (
            <div className="search-results">
              {results.concepts.length + results.papers.length + results.authors.length === 0 && (
                <div className="search-empty">No match for “{results.query}”.</div>
              )}
              {results.concepts.length > 0 && <div className="search-group">Concepts</div>}
              {results.concepts.map((c) => (
                <button
                  key={c.id}
                  type="button"
                  className="search-item"
                  onMouseDown={() => {
                    void focusConcept(c.id);
                    setSearchOpen(false);
                  }}
                >
                  <TypeDot type={c.concept_type} />
                  <span className="search-item-label">{c.label}</span>
                  <span className="search-item-sub">
                    {conceptType(c.concept_type).name} · {c.papers} paper{c.papers === 1 ? "" : "s"}
                  </span>
                </button>
              ))}
              {results.papers.length > 0 && <div className="search-group">Papers</div>}
              {results.papers.map((p) => (
                <button
                  key={p.doc_id}
                  type="button"
                  className="search-item"
                  onMouseDown={() => {
                    void focusPaper(p.doc_id);
                    setSearchOpen(false);
                  }}
                >
                  <FileText size={14} />
                  <span className="search-item-label">{p.title}</span>
                  <span className="search-item-sub">{p.year ?? ""}</span>
                </button>
              ))}
              {results.authors.length > 0 && <div className="search-group">Authors</div>}
              {results.authors.map((a) => (
                <button
                  key={a.id}
                  type="button"
                  className="search-item"
                  onMouseDown={() => {
                    if (a.paper_ids.length > 1) navigate({ page: "compare", docIds: a.paper_ids });
                    else if (a.paper_ids[0]) void focusPaper(a.paper_ids[0]);
                    setSearchOpen(false);
                  }}
                >
                  <User size={14} />
                  <span className="search-item-label">{a.name}</span>
                  <span className="search-item-sub">
                    {a.paper_ids.length} paper{a.paper_ids.length === 1 ? "" : "s"}
                  </span>
                </button>
              ))}
            </div>
          )}
        </div>

        <div className="bar-actions">
          <button
            type="button"
            className={`btn ${filtersOpen ? "active" : ""}`}
            onClick={() => setFiltersOpen((v) => !v)}
            title="Show or hide the filters"
          >
            <Filter size={15} /> Filters
          </button>
          <button
            type="button"
            className="btn"
            onClick={() => setFullscreen((v) => !v)}
            title={fullscreen ? "Exit full screen (Esc)" : "Use the whole screen for the graph"}
          >
            {fullscreen ? <Minimize2 size={15} /> : <Maximize2 size={15} />}
            {fullscreen ? "Exit full screen" : "Full screen"}
          </button>
        </div>
      </div>

      <div className={`explore-body ${filtersOpen ? "with-filters" : ""} ${selection ? "with-panel" : ""}`}>
        {/* ---------- Filters ---------- */}
        {filtersOpen && (
          <aside className="filters">
            <div className="filter-block">
              <div className="filter-title">Relations to show</div>
              <div className="preset-row">
                <button type="button" className="btn small" onClick={() => setRelations(new Set(KEY_RELATIONS))}>
                  Key only
                </button>
                <button type="button" className="btn small" onClick={() => setRelations(new Set(DEFAULT_RELATIONS))}>
                  All informative
                </button>
                <button
                  type="button"
                  className="btn small"
                  onClick={() => setRelations(new Set(RELATIONS.map((r) => r.code)))}
                >
                  Everything
                </button>
              </div>
              {RELATIONS.map((r) => (
                <label key={r.code} className="check-row" title={r.description}>
                  <input
                    type="checkbox"
                    checked={relations.has(r.code)}
                    onChange={() => toggle(relations, r.code, setRelations)}
                  />
                  <span className="relation-swatch" style={{ background: r.color }} />
                  <span className="check-label">{r.short}</span>
                  <span className="check-count">{relationCounts[r.code] ?? ""}</span>
                </label>
              ))}
            </div>

            <div className="filter-block">
              <div className="filter-title" title="Keep only the links stated by the most papers and sentences">
                Strongest links: {Math.min(linkLimit, view.totalRelations)} of {view.totalRelations}
              </div>
              <input
                type="range"
                min={5}
                max={Math.max(10, view.totalRelations)}
                step={1}
                value={Math.min(linkLimit, Math.max(10, view.totalRelations))}
                onChange={(e) => setLinkLimit(Number(e.target.value))}
              />
              <div className="range-hint">
                <span>fewer, stronger</span>
                <span>all</span>
              </div>
            </div>

            <div className="filter-block">
              <div className="filter-title">Concept types</div>
              {CONCEPT_TYPES.map((t) => (
                <label key={t.code} className="check-row" title={t.description}>
                  <input type="checkbox" checked={types.has(t.code)} onChange={() => toggle(types, t.code, setTypes)} />
                  <TypeDot type={t.code} />
                  <span className="check-label">{t.plural}</span>
                </label>
              ))}
            </div>

            <div className="filter-block">
              <div className="filter-title" title="Hide relations the model is not sure about">
                Minimum model confidence: {Math.round(minScore * 100)}%
              </div>
              <input
                type="range"
                min={0.5}
                max={0.99}
                step={0.01}
                value={minScore}
                onChange={(e) => setMinScore(Number(e.target.value))}
              />
            </div>

            {history.length === 0 && !focus && (
              <div className="filter-block">
                <div className="filter-title">Concepts in the overview: {maxConcepts}</div>
                <input
                  type="range"
                  min={10}
                  max={120}
                  step={5}
                  value={maxConcepts}
                  onChange={(e) => setMaxConcepts(Number(e.target.value))}
                />
              </div>
            )}

            <div className="filter-block">
              <label className="check-row">
                <input type="checkbox" checked={showPapers} onChange={() => setShowPapers((v) => !v)} />
                <FileText size={13} />
                <span className="check-label">Show papers</span>
              </label>
              <label className="check-row">
                <input type="checkbox" checked={edgeLabels} onChange={() => setEdgeLabels((v) => !v)} />
                <span className="check-label">Name every link</span>
              </label>
            </div>
          </aside>
        )}

        {/* ---------- Canvas ---------- */}
        <div className="canvas-area">
          <div className="canvas-header">
            <div className="crumbs">
              {history.length > 0 && (
                <button type="button" className="btn small" onClick={goBack} title="Back to the previous view">
                  <ArrowLeft size={14} /> Back
                </button>
              )}
              <span className="crumb-title" title={title}>
                {title}
              </span>
              <span className="crumb-meta">
                {conceptCount} concept{conceptCount === 1 ? "" : "s"}
                {paperCount > 0 && ` · ${paperCount} paper${paperCount === 1 ? "" : "s"}`} · {view.shownRelations} link
                {view.shownRelations === 1 ? "" : "s"}
              </span>
              {loading && <Spinner />}
            </div>
            <div className="canvas-tools">
              <button type="button" className="icon-btn" onClick={() => canvasRef.current?.zoom(1.25)} title="Zoom in">
                <Plus size={16} />
              </button>
              <button type="button" className="icon-btn" onClick={() => canvasRef.current?.zoom(0.8)} title="Zoom out">
                <Minus size={16} />
              </button>
              <button type="button" className="icon-btn" onClick={() => canvasRef.current?.fit()} title="Fit to screen">
                <Network size={16} />
              </button>
              <button
                type="button"
                className="icon-btn"
                onClick={() => canvasRef.current?.relayout()}
                title="Rearrange the layout"
              >
                <Shuffle size={16} />
              </button>
              <button type="button" className="icon-btn" onClick={() => void loadOverview()} title="Back to the overview">
                <RefreshCw size={16} />
              </button>
            </div>
          </div>

          {error && <ErrorBanner message={error} onRetry={() => void loadOverview()} />}

          <div className="canvas-frame">
            {!loading && view.graph.nodes.length === 0 ? (
              <EmptyState icon={<Sparkles size={28} />} title="Nothing to show with these filters">
                {scope === "uploaded" && !hasUserPapers ? (
                  <>
                    You have not added any papers yet.{" "}
                    <button type="button" className="link" onClick={() => navigate({ page: "add" })}>
                      Add papers
                    </button>{" "}
                    or switch to the SciERC abstracts.
                  </>
                ) : (
                  <>Try turning on more relation types, lowering the confidence, or pick “All informative”.</>
                )}
              </EmptyState>
            ) : (
              <GraphCanvas
                ref={canvasRef}
                graph={view.graph}
                selectedId={selectedId}
                onSelect={setSelection}
                onExpand={(n) => void expand(n)}
                alwaysShowEdgeLabels={edgeLabels}
              />
            )}

            <div className={`legend ${legendOpen ? "" : "collapsed"}`}>
              <button type="button" className="legend-toggle" onClick={() => setLegendOpen((v) => !v)}>
                {legendOpen ? <EyeOff size={13} /> : <Eye size={13} />} Legend
              </button>
              {legendOpen && (
                <div className="legend-body">
                  <div className="legend-row">
                    {CONCEPT_TYPES.map((t) => (
                      <span key={t.code} className="legend-item">
                        <TypeDot type={t.code} /> {t.plural}
                      </span>
                    ))}
                    <span className="legend-item">
                      <span className="legend-paper" /> Paper
                    </span>
                  </div>
                  <div className="legend-row">
                    {RELATIONS.filter((r) => relations.has(r.code)).map((r) => (
                      <span key={r.code} className="legend-item">
                        <span className="legend-line" style={{ background: r.color }} /> {r.short}
                      </span>
                    ))}
                  </div>
                  <div className="legend-hint">
                    Click to inspect · double-click to expand · bigger circle = more papers · thicker line = stated more often
                  </div>
                </div>
              )}
            </div>
          </div>
        </div>

        {/* ---------- Side panel ---------- */}
        {selection && (
          <aside className="side-panel">
            <button type="button" className="icon-btn panel-close" onClick={() => setSelection(null)} aria-label="Close">
              <X size={16} />
            </button>
            {selection.type === "node" && selection.node.kind === "concept" && (
              <ConceptPanel
                conceptId={selection.node.id}
                minScore={minScore}
                includeConjunction={includeConjunction}
                onFocus={(id) => void focusConcept(id)}
                onExpand={() => void expand(selection.node)}
                onOpenPaper={(docId) => void focusPaper(docId)}
                onRelation={(edge) => setSelection({ type: "edge", edge })}
              />
            )}
            {selection.type === "node" && selection.node.kind === "paper" && (
              <PaperPanel
                docId={selection.node.id}
                navigate={navigate}
                onFocusConcept={(id) => void focusConcept(id)}
                onShowGraph={() => void focusPaper(selection.node.id)}
              />
            )}
            {selection.type === "edge" && (
              <RelationPanel
                edge={selection.edge}
                labels={Object.fromEntries(graph.nodes.map((n) => [n.id, n]))}
                onFocusConcept={(id) => void focusConcept(id)}
                onOpenPaper={(docId) => void focusPaper(docId)}
                navigate={navigate}
              />
            )}
          </aside>
        )}
      </div>
    </div>
  );
}
