import { useEffect, useRef, useState } from "react";
import cytoscape, { type Core } from "cytoscape";
import { Expand, RefreshCw, Search } from "lucide-react";
import { api } from "../api";
import type { GraphEdge, GraphNode, RelationEvidence, SearchHit, SubgraphPayload } from "../types";

const NODE_COLORS: Record<string, string> = {
  Document: "#1d4ed8",
  Method: "#059669",
  Task: "#7c3aed",
  Dataset: "#d97706",
  Metric: "#db2777",
  OtherTerm: "#475569",
  Concept: "#0891b2",
  Person: "#0284c7",
  Organization: "#9333ea",
};

interface GraphExplorerProps {
  initialFocusId?: string | null;
  onOpenDocument?: (docId: string) => void;
}

function renderHighlightedEvidence(sentence: string, headText: string, tailText: string) {
  if (!sentence) return <span>Aucune phrase de preuve.</span>;
  const escaped = [headText, tailText]
    .filter((t) => t && t.trim().length > 0)
    .sort((a, b) => b.length - a.length)
    .map((t) => t.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
  if (!escaped.length) return <span>{sentence}</span>;

  const regex = new RegExp(`(${escaped.join("|")})`, "gi");
  const parts = sentence.split(regex);
  return (
    <span>
      {parts.map((part, idx) => {
        if (headText && part.toLowerCase() === headText.toLowerCase()) {
          return (
            <span key={idx} className="mark-head">
              {part}
            </span>
          );
        }
        if (tailText && part.toLowerCase() === tailText.toLowerCase()) {
          return (
            <span key={idx} className="mark-tail">
              {part}
            </span>
          );
        }
        return <span key={idx}>{part}</span>;
      })}
    </span>
  );
}

export function GraphExplorer({ initialFocusId, onOpenDocument }: GraphExplorerProps) {
  const cyRef = useRef<HTMLDivElement | null>(null);
  const cyInstance = useRef<Core | null>(null);

  const [subgraph, setSubgraph] = useState<SubgraphPayload>({ center_id: null, nodes: [], edges: [] });
  const [searchQuery, setSearchQuery] = useState("");
  const [searchHits, setSearchHits] = useState<SearchHit[]>([]);
  const [minScore, setMinScore] = useState(0.5);
  const [splitFilter, setSplitFilter] = useState<string>("inference");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [selectedNode, setSelectedNode] = useState<GraphNode | null>(null);
  const [selectedEdge, setSelectedEdge] = useState<GraphEdge | null>(null);
  const [evidence, setEvidence] = useState<RelationEvidence | null>(null);

  async function loadOverview(score = minScore, split = splitFilter) {
    setLoading(true);
    setError(null);
    try {
      const data = await api.graphOverview({
        limit: 70,
        min_score: score,
        split: split || undefined,
      });
      setSubgraph(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Erreur de chargement du graphe");
    } finally {
      setLoading(false);
    }
  }

  async function loadNodeNeighbors(nodeId: string, merge = false) {
    setLoading(true);
    setError(null);
    try {
      const data = await api.getNeighbors({ nodeId, minScore, limit: 80 });
      if (!merge) {
        setSubgraph(data);
      } else {
        setSubgraph((prev) => {
          const nodeMap = new Map(prev.nodes.map((n) => [n.id, n]));
          for (const n of data.nodes) nodeMap.set(n.id, n);
          const edgeMap = new Map(prev.edges.map((e) => [e.id, e]));
          for (const e of data.edges) edgeMap.set(e.id, e);
          return { center_id: nodeId, nodes: Array.from(nodeMap.values()), edges: Array.from(edgeMap.values()) };
        });
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Erreur d'exploration des voisins");
    } finally {
      setLoading(false);
    }
  }

  async function handleSearch(e: React.FormEvent) {
    e.preventDefault();
    if (!searchQuery.trim()) return;
    setError(null);
    try {
      const res = await api.searchGraph(searchQuery.trim());
      setSearchHits(res.hits);
      if (res.hits.length > 0) {
        await loadNodeNeighbors(res.hits[0].id, false);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Erreur de recherche");
    }
  }

  useEffect(() => {
    if (initialFocusId) {
      void loadNodeNeighbors(initialFocusId, false);
    } else {
      void loadOverview(minScore, splitFilter);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [initialFocusId]);

  useEffect(() => {
    if (!cyRef.current) return;
    const elements = [
      ...subgraph.nodes.map((n) => ({
        data: {
          id: n.id,
          label: n.label.length > 28 ? `${n.label.slice(0, 26)}…` : n.label,
          fullLabel: n.label,
          node_type: n.node_type,
          color: NODE_COLORS[n.node_type] ?? "#64748b",
          raw: n,
        },
      })),
      ...subgraph.edges.map((edge) => ({
        data: {
          id: edge.id,
          source: edge.source,
          target: edge.target,
          label: edge.label,
          raw: edge,
        },
      })),
    ];

    if (cyInstance.current) {
      cyInstance.current.destroy();
    }

    const cy = cytoscape({
      container: cyRef.current,
      elements,
      style: [
        {
          selector: "node",
          style: {
            "background-color": "data(color)",
            label: "data(label)",
            color: "#0f172a",
            "font-size": 11,
            "font-weight": 600,
            "text-valign": "bottom",
            "text-margin-y": 5,
            "text-background-color": "#ffffff",
            "text-background-opacity": 0.85,
            "text-background-padding": "2px",
            width: 28,
            height: 28,
            "border-width": 2,
            "border-color": "#ffffff",
          },
        },
        {
          selector: 'node[node_type = "Document"]',
          style: {
            shape: "round-rectangle",
            width: 34,
            height: 30,
          },
        },
        {
          selector: "node:selected",
          style: {
            "border-color": "#0f172a",
            "border-width": 3,
          },
        },
        {
          selector: "edge",
          style: {
            width: 1.8,
            "line-color": "#94a3b8",
            "target-arrow-color": "#94a3b8",
            "target-arrow-shape": "triangle",
            "curve-style": "bezier",
            label: "data(label)",
            "font-size": 9,
            color: "#475569",
            "text-rotation": "autorotate",
            "text-background-color": "#ffffff",
            "text-background-opacity": 0.85,
            "text-background-padding": "1px",
          },
        },
        {
          selector: "edge:selected",
          style: {
            width: 3,
            "line-color": "#2563eb",
            "target-arrow-color": "#2563eb",
            color: "#1d4ed8",
          },
        },
      ],
      layout: {
        name: "cose",
        animate: false,
        nodeRepulsion: () => 5500,
        idealEdgeLength: () => 110,
        padding: 32,
      },
    });

    cy.on("tap", "node", (evt) => {
      const raw = evt.target.data("raw") as GraphNode;
      setSelectedNode(raw);
      setSelectedEdge(null);
      setEvidence(null);
    });

    cy.on("dbltap", "node", (evt) => {
      const raw = evt.target.data("raw") as GraphNode;
      void loadNodeNeighbors(raw.id, true);
    });

    cy.on("tap", "edge", async (evt) => {
      const raw = evt.target.data("raw") as GraphEdge;
      setSelectedEdge(raw);
      setSelectedNode(null);
      const relId = raw.properties.relation_id;
      if (typeof relId === "string" && relId.length > 0) {
        try {
          const ev = await api.getRelationEvidence(relId);
          setEvidence(ev);
        } catch {
          setEvidence(null);
        }
      } else {
        setEvidence(null);
      }
    });

    cyInstance.current = cy;
    return () => {
      cy.destroy();
      cyInstance.current = null;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [subgraph]);

  return (
    <div className="grid-explorer">
      <div className="card stack">
        <h2 className="section-title">Recherche & Filtres</h2>
        <form onSubmit={handleSearch} className="row">
          <input
            className="input"
            placeholder="Concept, entité, titre, auteur..."
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
          />
          <button type="submit" className="btn primary" title="Rechercher">
            <Search size={15} />
          </button>
        </form>

        <div>
          <label className="muted" style={{ display: "block", marginBottom: 4 }}>
            Source / Split (aperçu)
          </label>
          <select
            className="select"
            value={splitFilter}
            onChange={(e) => {
              const next = e.target.value;
              setSplitFilter(next);
              void loadOverview(minScore, next);
            }}
          >
            <option value="inference">PDF ingérés (inference)</option>
            <option value="train">SciERC Gold (train)</option>
            <option value="dev">SciERC Gold (dev)</option>
            <option value="test">SciERC Gold (test)</option>
            <option value="">Tous les splits</option>
          </select>
        </div>

        <div>
          <label className="muted" style={{ display: "flex", justifyContent: "space-between", marginBottom: 4 }}>
            <span>Score minimum relation</span>
            <strong>{minScore.toFixed(2)}</strong>
          </label>
          <input
            type="range"
            min={0.5}
            max={1}
            step={0.05}
            value={minScore}
            style={{ width: "100%" }}
            onChange={(e) => setMinScore(Number(e.target.value))}
            onMouseUp={() => void loadOverview(minScore, splitFilter)}
          />
        </div>

        <button className="btn" onClick={() => void loadOverview(minScore, splitFilter)} disabled={loading}>
          <RefreshCw size={14} /> Recharger l'aperçu
        </button>

        {searchHits.length > 0 && (
          <div className="stack" style={{ marginTop: 6 }}>
            <div className="muted">Résultats ({searchHits.length}) — cliquez pour explorer</div>
            <div className="stack" style={{ maxHeight: 310, overflowY: "auto" }}>
              {searchHits.map((hit) => (
                <div
                  key={hit.id}
                  className={`list-item ${subgraph.center_id === hit.id ? "selected" : ""}`}
                  onClick={() => void loadNodeNeighbors(hit.id, false)}
                >
                  <div style={{ fontWeight: 600, fontSize: 13 }}>{hit.label}</div>
                  <div className="muted">{hit.subtitle ?? hit.node_type}</div>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>

      <div className="stack">
        {error && <div className="error-banner">{error}</div>}
        <div className="cy-wrapper">
          <div className="cy-toolbar">
            <div className="pill info">
              {subgraph.nodes.length} nœuds · {subgraph.edges.length} arêtes
            </div>
            <div className="pill">Double-clic sur un nœud = étendre ses voisins</div>
          </div>
          <div ref={cyRef} className="cy-canvas" />
        </div>
        <div className="legend">
          {Object.entries(NODE_COLORS).map(([label, color]) => (
            <span key={label} className="legend-item">
              <span className="legend-dot" style={{ background: color }} />
              {label}
            </span>
          ))}
        </div>
      </div>

      <div className="card stack">
        <h2 className="section-title">Inspecteur & Provenance</h2>
        {!selectedNode && !selectedEdge && (
          <p className="muted">
            Cliquez sur un nœud pour voir ses propriétés ou sur une arête pour inspecter la phrase de preuve,
            la page et le score du modèle.
          </p>
        )}

        {selectedNode && (
          <div className="stack">
            <div className="row" style={{ justifyContent: "space-between" }}>
              <span className="pill info">{selectedNode.node_type}</span>
              <button className="btn" onClick={() => void loadNodeNeighbors(selectedNode.id, true)}>
                <Expand size={14} /> Étendre
              </button>
            </div>
            <div style={{ fontWeight: 700, fontSize: 15 }}>{selectedNode.label}</div>
            <div className="muted" style={{ wordBreak: "break-all" }}>
              ID : {selectedNode.id}
            </div>
            {typeof selectedNode.properties.doc_id === "string" && onOpenDocument && (
              <button
                className="btn primary"
                onClick={() => onOpenDocument(String(selectedNode.properties.doc_id))}
              >
                Ouvrir le document source
              </button>
            )}
            {selectedNode.node_type === "Document" && onOpenDocument && (
              <button className="btn primary" onClick={() => onOpenDocument(selectedNode.id)}>
                Voir la fiche document
              </button>
            )}
            <div className="stack">
              {Object.entries(selectedNode.properties).map(([k, v]) => (
                <div key={k} style={{ fontSize: 13, display: "flex", justifyContent: "space-between", gap: 8 }}>
                  <span className="muted">{k}</span>
                  <span style={{ fontWeight: 500, textAlign: "right", wordBreak: "break-word" }}>{String(v)}</span>
                </div>
              ))}
            </div>
          </div>
        )}

        {selectedEdge && (
          <div className="stack">
            <span className="pill info">{selectedEdge.label}</span>
            {evidence ? (
              <>
                <div style={{ fontSize: 13 }}>
                  <span className="mark-head">{evidence.head.text}</span>{" "}
                  <strong>— {evidence.graph_label} →</strong>{" "}
                  <span className="mark-tail">{evidence.tail.text}</span>
                </div>
                <div className="evidence-box">
                  {renderHighlightedEvidence(
                    evidence.evidence_sentence,
                    evidence.head.text,
                    evidence.tail.text
                  )}
                </div>
                <div className="stack" style={{ fontSize: 13 }}>
                  <div>
                    <strong>Document :</strong> {evidence.doc_title ?? evidence.source_doc_id}
                  </div>
                  <div>
                    <strong>Page / Section :</strong>{" "}
                    {evidence.page ? `p.${evidence.page}` : "N/A"}
                    {evidence.section ? ` · ${evidence.section}` : ""}
                  </div>
                  <div>
                    <strong>Modèle :</strong> {evidence.model_name} ({evidence.model_version})
                  </div>
                  <div>
                    <strong>Confiance :</strong>{" "}
                    {evidence.score !== null ? evidence.score.toFixed(4) : "Gold annotation"}
                  </div>
                </div>
                {onOpenDocument && (
                  <button className="btn primary" onClick={() => onOpenDocument(evidence.doc_id)}>
                    Voir la fiche document
                  </button>
                )}
              </>
            ) : (
              <div className="stack">
                <div className="muted">Arête structurelle : {selectedEdge.source} → {selectedEdge.target}</div>
                {typeof selectedEdge.properties.evidence_sentence === "string" && (
                  <div className="evidence-box">{selectedEdge.properties.evidence_sentence}</div>
                )}
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
