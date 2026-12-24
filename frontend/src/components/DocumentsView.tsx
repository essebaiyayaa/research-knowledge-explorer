import { useEffect, useState } from "react";
import { AlertTriangle, BookOpen, ExternalLink, Network, Sparkles } from "lucide-react";
import { api } from "../api";
import type { DocumentDetail, DocumentSummary } from "../types";

interface DocumentsViewProps {
  selectedDocId: string | null;
  onSelectDoc: (docId: string) => void;
  onExploreGraph: (docId: string) => void;
  onRecommendDoc: (docId: string) => void;
}

export function DocumentsView({
  selectedDocId,
  onSelectDoc,
  onExploreGraph,
  onRecommendDoc,
}: DocumentsViewProps) {
  const [docs, setDocs] = useState<DocumentSummary[]>([]);
  const [total, setTotal] = useState(0);
  const [split, setSplit] = useState<string>("");
  const [search, setSearch] = useState("");
  const [detail, setDetail] = useState<DocumentDetail | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function loadList(nextSplit = split, nextSearch = search) {
    setLoading(true);
    setError(null);
    try {
      const res = await api.listDocuments({
        split: nextSplit || undefined,
        q: nextSearch.trim() || undefined,
        limit: 50,
      });
      setDocs(res.items);
      setTotal(res.total);
      if (!selectedDocId && res.items.length > 0) {
        onSelectDoc(res.items[0].doc_id);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Erreur de chargement des documents");
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    void loadList(split, search);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [split]);

  useEffect(() => {
    if (!selectedDocId) {
      setDetail(null);
      return;
    }
    let cancelled = false;
    api
      .getDocument(selectedDocId)
      .then((res) => {
        if (!cancelled) setDetail(res);
      })
      .catch((err) => {
        if (!cancelled) setError(err instanceof Error ? err.message : "Document introuvable");
      });
    return () => {
      cancelled = true;
    };
  }, [selectedDocId]);

  return (
    <div className="grid-2">
      <div className="card stack">
        <div className="row" style={{ justifyContent: "space-between" }}>
          <h2 className="section-title" style={{ margin: 0 }}>
            Documents ({total})
          </h2>
        </div>

        <select className="select" value={split} onChange={(e) => setSplit(e.target.value)}>
          <option value="">Tous les splits</option>
          <option value="inference">PDF ingérés (inference)</option>
          <option value="train">SciERC train</option>
          <option value="dev">SciERC dev</option>
          <option value="test">SciERC test</option>
        </select>

        <form
          className="row"
          onSubmit={(e) => {
            e.preventDefault();
            void loadList(split, search);
          }}
        >
          <input
            className="input"
            placeholder="Filtrer par titre ou ID..."
            value={search}
            onChange={(e) => setSearch(e.target.value)}
          />
          <button className="btn" type="submit" disabled={loading}>
            OK
          </button>
        </form>

        <div className="stack" style={{ maxHeight: 560, overflowY: "auto" }}>
          {docs.map((doc) => (
            <div
              key={doc.doc_id}
              className={`list-item ${selectedDocId === doc.doc_id ? "selected" : ""}`}
              onClick={() => onSelectDoc(doc.doc_id)}
            >
              <div style={{ fontWeight: 600, fontSize: 13 }}>
                {doc.title ?? doc.source_doc_id}
              </div>
              <div className="row" style={{ marginTop: 4, flexWrap: "wrap" }}>
                <span className="pill info">{doc.split}</span>
                {doc.year && <span className="pill">{doc.year}</span>}
                <span className={`pill ${doc.status === "done" ? "ok" : "warn"}`}>{doc.status}</span>
                <span className="muted">
                  {doc.entity_count} ent. · {doc.relation_count} rel.
                </span>
              </div>
            </div>
          ))}
        </div>
      </div>

      <div className="stack">
        {error && <div className="error-banner">{error}</div>}
        {!detail ? (
          <div className="card muted">Sélectionnez un document pour inspecter son contenu et son graphe.</div>
        ) : (
          <div className="card stack">
            <div className="row" style={{ justifyContent: "space-between", flexWrap: "wrap" }}>
              <div>
                <h2 style={{ margin: 0, fontSize: 19 }}>{detail.title ?? detail.source_doc_id}</h2>
                <div className="muted" style={{ marginTop: 4 }}>
                  Fichier : <code>{detail.source_doc_id}</code> · {detail.sentence_count} phrases retenues
                </div>
              </div>
              <div className="row">
                <button className="btn" onClick={() => onExploreGraph(detail.doc_id)}>
                  <Network size={15} /> Explorer le graphe
                </button>
                <button className="btn primary" onClick={() => onRecommendDoc(detail.doc_id)}>
                  <Sparkles size={15} /> Articles similaires
                </button>
              </div>
            </div>

            <div className="row" style={{ flexWrap: "wrap" }}>
              <span className="pill info">split: {detail.split}</span>
              <span className={`pill ${detail.status === "done" ? "ok" : "warn"}`}>status: {detail.status}</span>
              {detail.doi && (
                <a
                  className="pill"
                  href={`https://doi.org/${detail.doi}`}
                  target="_blank"
                  rel="noreferrer"
                  style={{ textDecoration: "none" }}
                >
                  DOI: {detail.doi} <ExternalLink size={12} />
                </a>
              )}
              {detail.arxiv_id && <span className="pill">arXiv: {detail.arxiv_id}</span>}
              {detail.openalex_id && <span className="pill">OpenAlex: {detail.openalex_id}</span>}
              {detail.quality_flags.map((flag) => (
                <span key={flag} className="pill warn">
                  <AlertTriangle size={12} /> {flag}
                </span>
              ))}
            </div>

            {detail.authors.length > 0 && (
              <div>
                <h3 className="section-title">Auteurs & Affiliations</h3>
                <div className="row" style={{ flexWrap: "wrap" }}>
                  {detail.authors.map((a) => (
                    <span key={a.person_id} className="pill">
                      {a.name}
                      {a.organizations.length > 0 ? ` (${a.organizations.map((o) => o.name).join(", ")})` : ""}
                    </span>
                  ))}
                </div>
              </div>
            )}

            {detail.concepts.length > 0 && (
              <div>
                <h3 className="section-title">Concepts principaux ({detail.concepts.length})</h3>
                <div className="row" style={{ flexWrap: "wrap" }}>
                  {detail.concepts.slice(0, 24).map((c) => (
                    <span key={c.canonical_id} className="pill">
                      <strong>{c.name}</strong> · {c.graph_display_type} ({c.mentions})
                    </span>
                  ))}
                </div>
              </div>
            )}

            <div>
              <h3 className="section-title">
                <BookOpen size={15} style={{ verticalAlign: "middle", marginRight: 6 }} />
                Relations extraites ({detail.relations.length})
              </h3>
              <div className="stack" style={{ maxHeight: 340, overflowY: "auto" }}>
                {detail.relations.slice(0, 40).map((rel) => (
                  <div key={rel.relation_id} className="list-item" style={{ cursor: "default" }}>
                    <div className="row" style={{ justifyContent: "space-between", flexWrap: "wrap" }}>
                      <div>
                        <span className="mark-head">{rel.head_text}</span>{" "}
                        <strong>— {rel.graph_label} →</strong>{" "}
                        <span className="mark-tail">{rel.tail_text}</span>
                      </div>
                      <span className="pill">
                        {rel.model_name}
                        {rel.score !== null ? ` · ${rel.score.toFixed(2)}` : ""}
                        {rel.page ? ` · p.${rel.page}` : ""}
                      </span>
                    </div>
                    <div className="muted" style={{ marginTop: 6 }}>
                      {rel.evidence_sentence}
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
