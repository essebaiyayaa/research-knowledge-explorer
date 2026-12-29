import { useEffect, useMemo, useState } from "react";
import { ArrowRightLeft, BookOpen, ExternalLink, FileText, GitCompare, Network, Sparkles, Waypoints } from "lucide-react";
import { api } from "../api";
import { CONCEPT_TYPES, cleanLabel, conceptType, isInformative, isUserPaper, modelName, relationInfo, sourceName } from "../labels";
import type { ConceptDetail, DocumentDetail, RelationInstances, XEdge, XNode } from "../types";
import { ConceptChip, Confidence, ErrorBanner, Evidence, RelationSentence, Section, Spinner } from "./ui";
import type { Navigate } from "../App";

/* ------------------------------------------------------------------ concept */

export function ConceptPanel({
  conceptId,
  minScore,
  includeConjunction,
  onFocus,
  onExpand,
  onOpenPaper,
  onRelation,
}: {
  conceptId: string;
  minScore: number;
  includeConjunction: boolean;
  onFocus: (id: string) => void;
  onExpand: () => void;
  onOpenPaper: (docId: string) => void;
  onRelation: (edge: XEdge) => void;
}) {
  const [detail, setDetail] = useState<ConceptDetail | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [showAllPapers, setShowAllPapers] = useState(false);

  useEffect(() => {
    let alive = true;
    setDetail(null);
    setError(null);
    api
      .exploreConcept(conceptId, { scope: "all", minScore, includeConjunction })
      .then((d) => alive && setDetail(d))
      .catch((e) => alive && setError(e instanceof Error ? e.message : "Could not load this concept."));
    return () => {
      alive = false;
    };
  }, [conceptId, minScore, includeConjunction]);

  if (error) return <ErrorBanner message={error} />;
  if (!detail) return <Spinner label="Loading concept…" />;

  const c = detail.concept;
  const info = conceptType(c.concept_type);
  const outgoing = detail.relations.filter((r) => r.source === conceptId || r.symmetric);
  const incoming = detail.relations.filter((r) => r.target === conceptId && !r.symmetric);
  const userPapers = detail.papers.filter((p) => isUserPaper(p.split));
  const papers = showAllPapers ? detail.papers : detail.papers.slice(0, 6);

  return (
    <div className="panel">
      <div className="panel-kicker" style={{ color: info.color }}>
        {info.name}
      </div>
      <h2 className="panel-title">{c.label}</h2>
      <p className="panel-lead">
        Mentioned {c.mentions} time{c.mentions === 1 ? "" : "s"} in {c.papers} paper{c.papers === 1 ? "" : "s"}
        {userPapers.length > 0 && `, including ${userPapers.length} of yours`}.
      </p>
      <div className="panel-actions">
        <button type="button" className="btn primary" onClick={() => onFocus(conceptId)}>
          <Waypoints size={15} /> Focus on this concept
        </button>
        <button type="button" className="btn" onClick={onExpand} title="Add its related concepts to the current graph">
          <Network size={15} /> Add neighbours
        </button>
      </div>

      {detail.relations.length === 0 && (
        <p className="muted">No relation with another concept passes the current filters.</p>
      )}

      {outgoing.length > 0 && (
        <Section title="What it relates to">
          <RelationList items={outgoing} selfId={conceptId} onFocus={onFocus} onRelation={onRelation} />
        </Section>
      )}
      {incoming.length > 0 && (
        <Section title="What relates to it">
          <RelationList items={incoming} selfId={conceptId} onFocus={onFocus} onRelation={onRelation} />
        </Section>
      )}

      <Section title={`Papers (${detail.papers.length})`}>
        <ul className="plain-list">
          {papers.map((p) => (
            <li key={p.doc_id}>
              <button type="button" className="list-link" onClick={() => onOpenPaper(p.doc_id)}>
                <FileText size={14} />
                <span className="list-link-text">{p.title}</span>
                <span className="list-link-meta">
                  {isUserPaper(p.split) ? "yours" : "SciERC"} · {p.mentions}×
                </span>
              </button>
            </li>
          ))}
        </ul>
        {detail.papers.length > 6 && (
          <button type="button" className="link" onClick={() => setShowAllPapers((v) => !v)}>
            {showAllPapers ? "Show fewer" : `Show all ${detail.papers.length}`}
          </button>
        )}
      </Section>

      {detail.examples.length > 0 && (
        <Section title="How it is used in the text">
          {detail.examples.slice(0, 4).map((ex, i) => (
            <div key={i} className="example">
              <Evidence sentence={ex.text} head={ex.mention} tail="" />
              <button type="button" className="example-source" onClick={() => onOpenPaper(ex.doc_id)}>
                {ex.paper}
              </button>
            </div>
          ))}
        </Section>
      )}
    </div>
  );
}

function RelationList({
  items,
  selfId,
  onFocus,
  onRelation,
}: {
  items: ConceptDetail["relations"];
  selfId: string;
  onFocus: (id: string) => void;
  onRelation: (edge: XEdge) => void;
}) {
  const [limit, setLimit] = useState(8);
  return (
    <>
      <ul className="relation-list">
        {items.slice(0, limit).map((r) => (
          <li key={r.id}>
            <RelationSentence
              head={r.source_label}
              headType={r.source_type}
              tail={r.target_label}
              tailType={r.target_type}
              relation={r.relation ?? ""}
              onHead={r.source === selfId ? undefined : () => onFocus(r.source)}
              onTail={r.target === selfId ? undefined : () => onFocus(r.target)}
            />
            <button type="button" className="evidence-link" onClick={() => onRelation(r)}>
              {r.count} sentence{r.count === 1 ? "" : "s"} · see evidence
            </button>
          </li>
        ))}
      </ul>
      {items.length > limit && (
        <button type="button" className="link" onClick={() => setLimit((l) => l + 10)}>
          Show more ({items.length - limit})
        </button>
      )}
    </>
  );
}

/* ----------------------------------------------------------------- relation */

export function RelationPanel({
  edge,
  labels,
  onFocusConcept,
  onOpenPaper,
  navigate,
}: {
  edge: XEdge;
  labels: Record<string, XNode>;
  onFocusConcept: (id: string) => void;
  onOpenPaper: (docId: string) => void;
  navigate: Navigate;
}) {
  const [data, setData] = useState<RelationInstances | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let alive = true;
    setData(null);
    setError(null);
    api
      .exploreRelation({ source: edge.source, target: edge.target, relation: edge.relation ?? "", scope: "all" })
      .then((d) => alive && setData(d))
      .catch((e) => alive && setError(e instanceof Error ? e.message : "Could not load the evidence."));
    return () => {
      alive = false;
    };
  }, [edge.source, edge.target, edge.relation]);

  const info = relationInfo(edge.relation);
  const src = labels[edge.source];
  const tgt = labels[edge.target];
  const papers = useMemo(() => new Set((data?.instances ?? []).map((i) => i.doc_id)), [data]);

  return (
    <div className="panel">
      <div className="panel-kicker" style={{ color: info.color }}>
        Relation · {info.short}
      </div>
      <div className="panel-relation">
        <RelationSentence
          head={data?.source.name || src?.label || ""}
          headType={data?.source.type ?? src?.concept_type}
          tail={data?.target.name || tgt?.label || ""}
          tailType={data?.target.type ?? tgt?.concept_type}
          relation={edge.relation ?? ""}
          onHead={() => onFocusConcept(edge.source)}
          onTail={() => onFocusConcept(edge.target)}
        />
      </div>
      <p className="panel-lead">{info.description}</p>
      {error && <ErrorBanner message={error} />}
      {!data && !error && <Spinner label="Loading evidence…" />}
      {data && (
        <>
          <p className="muted">
            Found in {data.instances.length} sentence{data.instances.length === 1 ? "" : "s"} from {papers.size} paper
            {papers.size === 1 ? "" : "s"}.
          </p>
          {data.instances.map((inst) => (
            <article key={inst.relation_id} className="evidence-card">
              <Evidence sentence={inst.sentence} head={inst.head} tail={inst.tail} />
              <div className="evidence-meta">
                <button type="button" className="list-link compact" onClick={() => onOpenPaper(inst.doc_id)}>
                  <FileText size={13} />
                  <span className="list-link-text">{inst.paper}</span>
                </button>
                <span className="meta-bits">
                  {inst.page ? <span>Page {inst.page}</span> : null}
                  <span>{modelName(inst.model_version, inst.gold)}</span>
                  {!inst.gold && <Confidence score={inst.score} />}
                </span>
              </div>
            </article>
          ))}
          {papers.size >= 2 && (
            <button
              type="button"
              className="btn"
              onClick={() => navigate({ page: "compare", docIds: [...papers].slice(0, 6) })}
            >
              <GitCompare size={15} /> Compare these papers
            </button>
          )}
        </>
      )}
      <div className="legend-mini">
        <mark className="mark-head">first term</mark> <ArrowRightLeft size={12} /> <mark className="mark-tail">second term</mark>
      </div>
    </div>
  );
}

/* -------------------------------------------------------------------- paper */

export function PaperPanel({
  docId,
  navigate,
  onFocusConcept,
  onShowGraph,
}: {
  docId: string;
  navigate: Navigate;
  onFocusConcept: (id: string) => void;
  onShowGraph: () => void;
}) {
  const [doc, setDoc] = useState<DocumentDetail | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let alive = true;
    setDoc(null);
    setError(null);
    api
      .getDocument(docId)
      .then((d) => alive && setDoc(d))
      .catch((e) => alive && setError(e instanceof Error ? e.message : "Could not load this paper."));
    return () => {
      alive = false;
    };
  }, [docId]);

  if (error) return <ErrorBanner message={error} />;
  if (!doc) return <Spinner label="Loading paper…" />;

  return (
    <div className="panel">
      <div className="panel-kicker">{sourceName(doc.split)}</div>
      <h2 className="panel-title">{doc.title || doc.source_doc_id}</h2>
      <PaperByline doc={doc} />
      <div className="panel-actions">
        <button type="button" className="btn primary" onClick={onShowGraph}>
          <Network size={15} /> Show its concepts
        </button>
        <button type="button" className="btn" onClick={() => navigate({ page: "papers", docId })}>
          <BookOpen size={15} /> Full details
        </button>
        <button type="button" className="btn" onClick={() => navigate({ page: "discover", docId })}>
          <Sparkles size={15} /> Similar papers
        </button>
        <button type="button" className="btn" onClick={() => navigate({ page: "compare", docIds: [docId] })}>
          <GitCompare size={15} /> Compare…
        </button>
      </div>
      <KeyConcepts doc={doc} onFocusConcept={onFocusConcept} />
    </div>
  );
}

export function PaperByline({ doc }: { doc: DocumentDetail }) {
  const authors = doc.authors.map((a) => a.name);
  const links = [
    doc.doi && { href: `https://doi.org/${doc.doi}`, label: "DOI" },
    doc.arxiv_id && { href: `https://arxiv.org/abs/${doc.arxiv_id}`, label: "arXiv" },
    doc.openalex_id && { href: `https://openalex.org/${doc.openalex_id}`, label: "OpenAlex" },
  ].filter(Boolean) as Array<{ href: string; label: string }>;
  return (
    <div className="byline">
      {authors.length > 0 && (
        <div className="byline-authors">
          {authors.slice(0, 6).join(", ")}
          {authors.length > 6 && ` and ${authors.length - 6} more`}
        </div>
      )}
      <div className="byline-meta">
        {[doc.year, doc.venue].filter(Boolean).join(" · ")}
        {links.map((l) => (
          <a key={l.label} href={l.href} target="_blank" rel="noreferrer" className="ext-link">
            {l.label} <ExternalLink size={11} />
          </a>
        ))}
      </div>
    </div>
  );
}

export function KeyConcepts({
  doc,
  onFocusConcept,
  perType = 8,
}: {
  doc: DocumentDetail;
  onFocusConcept: (id: string) => void;
  perType?: number;
}) {
  const grouped = CONCEPT_TYPES.map((t) => ({
    type: t,
    items: doc.concepts
      .filter((c) => c.graph_type === t.code && isInformative(c.name))
      .sort((a, b) => b.mentions - a.mentions),
  })).filter((g) => g.items.length > 0);
  if (!grouped.length) return <p className="muted">No concepts were extracted from this paper.</p>;
  return (
    <Section title="Key concepts">
      {grouped.map((g) => (
        <div key={g.type.code} className="concept-group">
          <div className="concept-group-title">{g.type.plural}</div>
          <div className="chip-row">
            {g.items.slice(0, perType).map((c) => (
              <ConceptChip
                key={c.canonical_id}
                label={cleanLabel(c.name)}
                type={c.graph_type}
                count={c.mentions}
                onClick={() => onFocusConcept(c.canonical_id)}
                title={`Mentioned ${c.mentions}× · click to explore`}
              />
            ))}
          </div>
        </div>
      ))}
    </Section>
  );
}

export function PaperRelations({
  doc,
  onFocusConcept,
  limit = 12,
}: {
  doc: DocumentDetail;
  onFocusConcept?: (canonicalId: string) => void;
  limit?: number;
}) {
  const [shown, setShown] = useState(limit);
  const [open, setOpen] = useState<string | null>(null);
  // One row per distinct statement (symmetric relations predicted in both directions appear once).
  const rows = useMemo(() => {
    const seen = new Set<string>();
    const out: DocumentDetail["relations"] = [];
    // Informative relations first ("used for", "evaluates", …), "mentioned together with" last.
    const priority: Record<string, number> = {
      USED_FOR: 0, EVALUATE_FOR: 0, PART_OF: 1, HYPONYM_OF: 1, FEATURE_OF: 1, COMPARE: 2, CONJUNCTION: 3,
    };
    const sorted = [...doc.relations]
      .filter((r) => isInformative(r.head_text) && isInformative(r.tail_text))
      .sort((a, b) => (priority[a.graph_label] ?? 2) - (priority[b.graph_label] ?? 2) || (b.score ?? 1) - (a.score ?? 1));
    for (const r of sorted) {
      const sym = relationInfo(r.graph_label).symmetric;
      const a = r.head_text.toLowerCase();
      const b = r.tail_text.toLowerCase();
      const key = `${r.graph_label}|${sym && a > b ? b : a}|${sym && a > b ? a : b}`;
      if (seen.has(key)) continue;
      seen.add(key);
      out.push(r);
    }
    return out;
  }, [doc]);
  const concepts = useMemo(() => new Map(doc.concepts.map((c) => [c.name.toLowerCase(), c.canonical_id])), [doc]);
  if (!rows.length) return <p className="muted">No relations were extracted from this paper.</p>;
  return (
    <>
      <ul className="relation-list">
        {rows.slice(0, shown).map((r) => {
          const headId = concepts.get(r.head_text.toLowerCase());
          const tailId = concepts.get(r.tail_text.toLowerCase());
          return (
            <li key={r.relation_id}>
              <RelationSentence
                head={cleanLabel(r.head_text)}
                headType={r.head_type}
                tail={cleanLabel(r.tail_text)}
                tailType={r.tail_type}
                relation={r.graph_label}
                onHead={onFocusConcept && headId ? () => onFocusConcept(headId) : undefined}
                onTail={onFocusConcept && tailId ? () => onFocusConcept(tailId) : undefined}
              />
              <button
                type="button"
                className="evidence-link"
                onClick={() => setOpen((o) => (o === r.relation_id ? null : r.relation_id))}
              >
                {open === r.relation_id ? "hide sentence" : "show sentence"}
                {r.page ? ` · page ${r.page}` : ""}
                {!r.is_gold && r.score !== null ? ` · ${Math.round(r.score * 100)}% sure` : ""}
              </button>
              {open === r.relation_id && <Evidence sentence={r.evidence_sentence} head={r.head_text} tail={r.tail_text} />}
            </li>
          );
        })}
      </ul>
      {rows.length > shown && (
        <button type="button" className="link" onClick={() => setShown((s) => s + 20)}>
          Show more ({rows.length - shown})
        </button>
      )}
    </>
  );
}
