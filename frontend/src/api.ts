import type {
  ComparePayload,
  ConceptDetail,
  ExploreSearch,
  RelationInstances,
  XGraph,
  DocumentDetail,
  DocumentSummary,
  GraphStats,
  HealthStatus,
  IngestJob,
  RecommendResponse,
  RelationEvidence,
  SearchHit,
  SubgraphPayload,
} from "./types";

const API_BASE = (import.meta.env.VITE_API_BASE as string | undefined)?.replace(/\/$/, "") ?? "";

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, init);
  if (!response.ok) {
    let detail = `HTTP ${response.status}`;
    try {
      const err = (await response.json()) as { detail?: string };
      if (err.detail) {
        detail = err.detail;
      }
    } catch {
      // ignore non-JSON body
    }
    throw new Error(detail);
  }
  return (await response.json()) as T;
}

export const api = {
  health: () => requestJson<HealthStatus>("/api/health"),
  stats: () => requestJson<GraphStats>("/api/stats"),

  listDocuments: (params: { split?: string; q?: string; limit?: number; offset?: number } = {}) => {
    const qs = new URLSearchParams();
    if (params.split) qs.set("split", params.split);
    if (params.q) qs.set("q", params.q);
    if (params.limit) qs.set("limit", String(params.limit));
    if (params.offset) qs.set("offset", String(params.offset));
    return requestJson<{ total: number; items: DocumentSummary[] }>(`/api/documents?${qs.toString()}`);
  },

  getDocument: (docId: string) => requestJson<DocumentDetail>(`/api/documents/${encodeURIComponent(docId)}`),

  graphOverview: (params: { limit?: number; min_score?: number; split?: string } = {}) => {
    const qs = new URLSearchParams();
    if (params.limit) qs.set("limit", String(params.limit));
    if (params.min_score !== undefined) qs.set("min_score", String(params.min_score));
    if (params.split) qs.set("split", params.split);
    return requestJson<SubgraphPayload>(`/api/graph/overview?${qs.toString()}`);
  },

  searchGraph: (query: string, nodeType?: string) => {
    const qs = new URLSearchParams({ q: query, limit: "25" });
    if (nodeType) qs.set("node_type", nodeType);
    return requestJson<{ query: string; hits: SearchHit[] }>(`/api/graph/search?${qs.toString()}`);
  },

  getNeighbors: (params: {
    nodeId: string;
    minScore?: number;
    entityTypes?: string[];
    relationLabels?: string[];
    limit?: number;
  }) => {
    const qs = new URLSearchParams({ node_id: params.nodeId });
    if (params.minScore !== undefined) qs.set("min_score", String(params.minScore));
    if (params.entityTypes?.length) qs.set("entity_types", params.entityTypes.join(","));
    if (params.relationLabels?.length) qs.set("relation_labels", params.relationLabels.join(","));
    if (params.limit) qs.set("limit", String(params.limit));
    return requestJson<SubgraphPayload>(`/api/graph/neighbors?${qs.toString()}`);
  },

  getRelationEvidence: (relationId: string) =>
    requestJson<RelationEvidence>(`/api/relations/evidence?relation_id=${encodeURIComponent(relationId)}`),

  recommendForDocument: (params: {
    docId: string;
    k?: number;
    mode?: string;
    wTfidf?: number;
    wSpecter2?: number;
    wGraph?: number;
    splits?: string[];
    onlyWithTitle?: boolean;
  }) => {
    const qs = new URLSearchParams({
      k: String(params.k ?? 8),
      mode: params.mode ?? "hybrid",
      w_tfidf: String(params.wTfidf ?? 0.2),
      w_specter2: String(params.wSpecter2 ?? 0.5),
      w_graph: String(params.wGraph ?? 0.3),
      only_with_title: String(Boolean(params.onlyWithTitle)),
    });
    if (params.splits?.length) qs.set("splits", params.splits.join(","));
    return requestJson<RecommendResponse>(`/api/recommend/${encodeURIComponent(params.docId)}?${qs.toString()}`);
  },

  recommendForQuery: (payload: {
    query: string;
    k?: number;
    mode?: string;
    w_tfidf?: number;
    w_specter2?: number;
    w_graph?: number;
    splits?: string[];
    only_with_title?: boolean;
  }) =>
    requestJson<RecommendResponse>("/api/recommend/query", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  ingestPdf: (file: File, noOpenAlex: boolean) => {
    const form = new FormData();
    form.append("file", file);
    form.append("no_openalex", String(noOpenAlex));
    return requestJson<IngestJob>("/api/ingest", { method: "POST", body: form });
  },

  getIngestJob: (jobId: string) => requestJson<IngestJob>(`/api/ingest/${encodeURIComponent(jobId)}`),

  ingestBatch: (files: File[], noOpenAlex: boolean) => {
    const form = new FormData();
    for (const file of files) form.append("files", file);
    form.append("no_openalex", String(noOpenAlex));
    return requestJson<IngestJob[]>("/api/ingest/batch", { method: "POST", body: form });
  },

  ingestIdentifiers: (identifiers: string[], noOpenAlex: boolean) =>
    requestJson<IngestJob[]>("/api/ingest/ids", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ identifiers, no_openalex: noOpenAlex }),
    }),

  listIngestJobs: () => requestJson<IngestJob[]>("/api/ingest/jobs"),

  exploreOverview: (params: {
    scope: string;
    maxConcepts?: number;
    minScore?: number;
    relations?: string[];
    includeConjunction?: boolean;
    conceptTypes?: string[];
  }) => {
    const qs = new URLSearchParams({ scope: params.scope });
    if (params.maxConcepts) qs.set("max_concepts", String(params.maxConcepts));
    if (params.minScore !== undefined) qs.set("min_score", String(params.minScore));
    if (params.relations?.length) qs.set("relations", params.relations.join(","));
    if (params.includeConjunction) qs.set("include_conjunction", "true");
    if (params.conceptTypes?.length) qs.set("concept_types", params.conceptTypes.join(","));
    return requestJson<XGraph>(`/api/explore/overview?${qs.toString()}`);
  },

  exploreConcept: (conceptId: string, params: { scope?: string; minScore?: number; includeConjunction?: boolean } = {}) => {
    const qs = new URLSearchParams({ concept_id: conceptId, scope: params.scope ?? "all" });
    if (params.minScore !== undefined) qs.set("min_score", String(params.minScore));
    if (params.includeConjunction) qs.set("include_conjunction", "true");
    return requestJson<ConceptDetail>(`/api/explore/concept?${qs.toString()}`);
  },

  exploreRelation: (params: { source: string; target: string; relation: string; scope?: string; papers?: string[] }) => {
    const qs = new URLSearchParams({
      source: params.source,
      target: params.target,
      relation: params.relation,
      scope: params.scope ?? "all",
    });
    if (params.papers?.length) qs.set("papers", params.papers.join(","));
    return requestJson<RelationInstances>(`/api/explore/relation?${qs.toString()}`);
  },

  explorePaper: (docId: string, params: { minScore?: number; includeConjunction?: boolean } = {}) => {
    const qs = new URLSearchParams({ doc_id: docId });
    if (params.minScore !== undefined) qs.set("min_score", String(params.minScore));
    if (params.includeConjunction) qs.set("include_conjunction", "true");
    return requestJson<XGraph>(`/api/explore/paper?${qs.toString()}`);
  },

  exploreSearch: (q: string) => requestJson<ExploreSearch>(`/api/explore/search?q=${encodeURIComponent(q)}`),

  compare: (docIds: string[], includeConjunction = false) =>
    requestJson<ComparePayload>("/api/compare", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ doc_ids: docIds, include_conjunction: includeConjunction }),
    }),
};
