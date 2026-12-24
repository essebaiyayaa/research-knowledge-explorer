import { useEffect, useState } from "react";
import { Network, Sparkles } from "lucide-react";
import { api } from "../api";
import type { DocumentSummary, RecommendationItem } from "../types";

interface RecommenderViewProps {
  initialDocId?: string | null;
  onExploreGraph: (docId: string) => void;
  onOpenDocument: (docId: string) => void;
}

export function RecommenderView({
  initialDocId,
  onExploreGraph,
  onOpenDocument,
}: RecommenderViewProps) {
  const [docs, setDocs] = useState<DocumentSummary[]>([]);
  const [inputMode, setInputMode] = useState<"doc" | "query">(initialDocId ? "doc" : "query");
  const [selectedDocId, setSelectedDocId] = useState<string>(initialDocId ?? "");
  const [queryText, setQueryText] = useState(
    "Named entity recognition and scientific relation extraction using SciBERT"
  );
  const [mode, setMode] = useState<"hybrid" | "tfidf" | "specter2" | "graph">("hybrid");
  const [wTfidf, setWTfidf] = useState(0.2);
  const [wSpecter2, setWSpecter2] = useState(0.5);
  const [wGraph, setWGraph] = useState(0.3);
  const [onlyWithTitle, setOnlyWithTitle] = useState(false);
  const [results, setResults] = useState<RecommendationItem[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api
      .listDocuments({ limit: 80 })
      .then((res) => {
        setDocs(res.items);
        if (!selectedDocId && res.items.length > 0) {
          setSelectedDocId(res.items[0].doc_id);
        }
      })
      .catch(() => {
        // ignore; handled on recommend call
      });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    if (initialDocId) {
      setInputMode("doc");
      setSelectedDocId(initialDocId);
      void runRecommend("doc", initialDocId);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [initialDocId]);

  async function runRecommend(targetMode = inputMode, targetDocId = selectedDocId) {
    setLoading(true);
    setError(null);
    try {
      if (targetMode === "doc") {
        if (!targetDocId) return;
        const res = await api.recommendForDocument({
          docId: targetDocId,
          k: 8,
          mode,
          wTfidf,
          wSpecter2,
          wGraph,
          onlyWithTitle,
        });
        setResults(res.items);
      } else {
        if (!queryText.trim()) return;
        const res = await api.recommendForQuery({
          query: queryText.trim(),
          k: 8,
          mode,
          w_tfidf: wTfidf,
          w_specter2: wSpecter2,
          w_graph: wGraph,
          only_with_title: onlyWithTitle,
        });
        setResults(res.items);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Erreur de recommandation");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="grid-2">
      <div className="card stack">
        <h2 className="section-title">Paramètres de recommandation</h2>

        <div className="row">
          <button
            className={`btn ${inputMode === "doc" ? "primary" : ""}`}
            style={{ flex: 1 }}
            onClick={() => setInputMode("doc")}
          >
            Par document
          </button>
          <button
            className={`btn ${inputMode === "query" ? "primary" : ""}`}
            style={{ flex: 1 }}
            onClick={() => setInputMode("query")}
          >
            Requête libre
          </button>
        </div>

        {inputMode === "doc" ? (
          <div>
            <label className="muted" style={{ display: "block", marginBottom: 4 }}>
              Document source
            </label>
            <select
              className="select"
              value={selectedDocId}
              onChange={(e) => setSelectedDocId(e.target.value)}
            >
              {docs.map((d) => (
                <option key={d.doc_id} value={d.doc_id}>
                  [{d.split}] {d.title ?? d.source_doc_id}
                </option>
              ))}
            </select>
          </div>
        ) : (
          <div>
            <label className="muted" style={{ display: "block", marginBottom: 4 }}>
              Requête scientifique (anglais)
            </label>
            <textarea
              className="input"
              rows={3}
              value={queryText}
              onChange={(e) => setQueryText(e.target.value)}
            />
          </div>
        )}

        <div>
          <label className="muted" style={{ display: "block", marginBottom: 4 }}>
            Stratégie
          </label>
          <select
            className="select"
            value={mode}
            onChange={(e) => setMode(e.target.value as "hybrid" | "tfidf" | "specter2" | "graph")}
          >
            <option value="hybrid">Hybride (TF-IDF + SPECTER2 + Graphe)</option>
            <option value="specter2">SPECTER2 seul (sémantique)</option>
            <option value="tfidf">TF-IDF seul (lexical)</option>
            <option value="graph">Graphe seul (concepts, relations, citations)</option>
          </select>
        </div>

        {mode === "hybrid" && (
          <div className="stack">
            <div>
              <label className="muted" style={{ display: "flex", justifyContent: "space-between" }}>
                <span>Poids TF-IDF</span>
                <strong>{wTfidf.toFixed(2)}</strong>
              </label>
              <input
                type="range"
                min={0}
                max={1}
                step={0.05}
                value={wTfidf}
                style={{ width: "100%" }}
                onChange={(e) => setWTfidf(Number(e.target.value))}
              />
            </div>
            <div>
              <label className="muted" style={{ display: "flex", justifyContent: "space-between" }}>
                <span>Poids SPECTER2</span>
                <strong>{wSpecter2.toFixed(2)}</strong>
              </label>
              <input
                type="range"
                min={0}
                max={1}
                step={0.05}
                value={wSpecter2}
                style={{ width: "100%" }}
                onChange={(e) => setWSpecter2(Number(e.target.value))}
              />
            </div>
            <div>
              <label className="muted" style={{ display: "flex", justifyContent: "space-between" }}>
                <span>Poids Graphe</span>
                <strong>{wGraph.toFixed(2)}</strong>
              </label>
              <input
                type="range"
                min={0}
                max={1}
                step={0.05}
                value={wGraph}
                style={{ width: "100%" }}
                onChange={(e) => setWGraph(Number(e.target.value))}
              />
            </div>
          </div>
        )}

        <label className="row" style={{ fontSize: 13, cursor: "pointer" }}>
          <input
            type="checkbox"
            checked={onlyWithTitle}
            onChange={(e) => setOnlyWithTitle(e.target.checked)}
          />
          Uniquement les articles avec titre (PDF)
        </label>

        <button className="btn primary" onClick={() => void runRecommend()} disabled={loading}>
          <Sparkles size={15} /> {loading ? "Calcul en cours..." : "Recommander"}
        </button>
      </div>

      <div className="stack">
        {error && <div className="error-banner">{error}</div>}
        {results.length === 0 ? (
          <div className="card muted">
            Lancez une recommandation pour comparer TF-IDF, SPECTER2, les signaux du graphe et leur fusion hybride.
          </div>
        ) : (
          results.map((item, idx) => (
            <div key={item.doc_id} className="card stack">
              <div className="row" style={{ justifyContent: "space-between", alignItems: "flex-start" }}>
                <div>
                  <div className="row">
                    <span className="pill info">#{idx + 1}</span>
                    <span className="pill">{item.split}</span>
                    {item.year && <span className="pill">{item.year}</span>}
                    <span className="pill ok">Score : {item.score.toFixed(3)}</span>
                  </div>
                  <h3 style={{ margin: "8px 0 4px", fontSize: 16 }}>
                    {item.title ?? item.source_doc_id}
                  </h3>
                  <div className="muted">{item.explanation.summary}</div>
                </div>
                <div className="row">
                  <button className="btn" onClick={() => onOpenDocument(item.doc_id)}>
                    Fiche
                  </button>
                  <button className="btn" onClick={() => onExploreGraph(item.doc_id)}>
                    <Network size={14} /> Graphe
                  </button>
                </div>
              </div>

              <div style={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: 10 }}>
                <div>
                  <div className="muted" style={{ display: "flex", justifyContent: "space-between" }}>
                    <span>TF-IDF</span>
                    <strong>{item.scores.tfidf.toFixed(3)}</strong>
                  </div>
                  <div className="score-bar-track">
                    <div
                      className="score-bar-fill"
                      style={{ width: `${Math.round(item.scores.tfidf_norm * 100)}%`, background: "#0ea5e9" }}
                    />
                  </div>
                </div>
                <div>
                  <div className="muted" style={{ display: "flex", justifyContent: "space-between" }}>
                    <span>SPECTER2</span>
                    <strong>{item.scores.specter2.toFixed(3)}</strong>
                  </div>
                  <div className="score-bar-track">
                    <div
                      className="score-bar-fill"
                      style={{ width: `${Math.round(item.scores.specter2_norm * 100)}%`, background: "#8b5cf6" }}
                    />
                  </div>
                </div>
                <div>
                  <div className="muted" style={{ display: "flex", justifyContent: "space-between" }}>
                    <span>Graphe</span>
                    <strong>{item.scores.graph.toFixed(3)}</strong>
                  </div>
                  <div className="score-bar-track">
                    <div
                      className="score-bar-fill"
                      style={{ width: `${Math.round(item.scores.graph_norm * 100)}%`, background: "#10b981" }}
                    />
                  </div>
                </div>
              </div>

              {item.explanation.shared_concepts.length > 0 && (
                <div className="row" style={{ flexWrap: "wrap" }}>
                  <span className="muted">Concepts partagés :</span>
                  {item.explanation.shared_concepts.slice(0, 6).map((c) => (
                    <span key={c.canonical_id} className="pill">
                      {c.name} ({c.graph_type})
                    </span>
                  ))}
                </div>
              )}

              {item.explanation.top_tfidf_terms.length > 0 && (
                <div className="row" style={{ flexWrap: "wrap" }}>
                  <span className="muted">Mots-clés TF-IDF :</span>
                  {item.explanation.top_tfidf_terms.map((t) => (
                    <span key={t.term} className="pill">
                      {t.term}
                    </span>
                  ))}
                </div>
              )}
            </div>
          ))
        )}
      </div>
    </div>
  );
}
