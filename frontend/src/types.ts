export interface HealthStatus {
  status: string;
  neo4j_connected: boolean;
  grobid_alive: boolean;
  grobid_url: string;
  predictor_mode: string;
  recommender_loaded: boolean;
  indexed_documents: number;
  openalex_configured?: boolean;
}

export interface GraphStats {
  nodes: Record<string, number>;
  relationships: Record<string, number>;
}

export interface DocumentSummary {
  doc_id: string;
  source_doc_id: string;
  split: string;
  title: string | null;
  year: number | null;
  doi: string | null;
  arxiv_id: string | null;
  openalex_id: string | null;
  status: string;
  match_method: string | null;
  quality_flags: string[];
  entity_count: number;
  relation_count: number;
}

export interface DocumentDetail extends DocumentSummary {
  status_message: string | null;
  venue: string | null;
  metadata_source: Record<string, string>;
  grobid_reference_count: number | null;
  openalex_referenced_works_count: number | null;
  authors: Array<{
    person_id: string;
    name: string;
    openalex_id: string | null;
    orcid: string | null;
    organizations: Array<{
      organization_id: string;
      name: string;
      openalex_id: string | null;
    }>;
  }>;
  citations: Array<{
    doc_id: string;
    openalex_id: string | null;
    title: string | null;
    year: number | null;
    status: string | null;
  }>;
  concepts: Array<{
    canonical_id: string;
    name: string;
    graph_type: string;
    graph_display_type: string;
    mentions: number;
  }>;
  relations: Array<{
    relation_id: string;
    head_entity_id: string;
    head_text: string;
    head_type: string;
    tail_entity_id: string;
    tail_text: string;
    tail_type: string;
    graph_label: string;
    score: number | null;
    page: number | null;
    evidence_sentence: string;
    model_name: string;
    is_gold: boolean;
  }>;
  sentence_count: number;
}

export interface GraphNode {
  id: string;
  label: string;
  node_type: string;
  properties: Record<string, unknown>;
}

export interface GraphEdge {
  id: string;
  source: string;
  target: string;
  label: string;
  properties: Record<string, unknown>;
}

export interface SubgraphPayload {
  center_id: string | null;
  nodes: GraphNode[];
  edges: GraphEdge[];
}

export interface SearchHit {
  id: string;
  label: string;
  node_type: string;
  score: number;
  subtitle: string | null;
  properties: Record<string, unknown>;
}

export interface RelationEvidence {
  relation_id: string;
  graph_label: string;
  original_label: string;
  symmetric: boolean;
  score: number | null;
  model_name: string;
  model_version: string;
  is_gold: boolean;
  evidence_sentence: string;
  page: number | null;
  section: string | null;
  doc_id: string;
  source_doc_id: string;
  doc_title: string | null;
  head: {
    entity_id: string;
    text: string;
    graph_type: string | null;
    graph_display_type: string | null;
    canonical_id: string | null;
  };
  tail: {
    entity_id: string;
    text: string;
    graph_type: string | null;
    graph_display_type: string | null;
    canonical_id: string | null;
  };
}

export interface RecommendationItem {
  doc_id: string;
  source_doc_id: string;
  title: string | null;
  split: string;
  year: number | null;
  doi: string | null;
  arxiv_id: string | null;
  openalex_id: string | null;
  status: string;
  score: number;
  scores: {
    tfidf: number;
    specter2: number;
    graph: number;
    tfidf_norm: number;
    specter2_norm: number;
    graph_norm: number;
  };
  explanation: {
    score: number;
    shared_concepts: Array<{
      canonical_id: string;
      name: string;
      graph_type: string;
      weight: number;
    }>;
    shared_relations: Array<{
      head_name: string;
      graph_label: string;
      tail_name: string;
    }>;
    shared_authors: Array<{
      person_id: string;
      name: string;
    }>;
    citation_link: string | null;
    shared_citations_count: number;
    top_tfidf_terms: Array<{
      term: string;
      weight: number;
    }>;
    summary: string;
  };
}

export interface RecommendResponse {
  query_doc_id: string | null;
  query_text: string | null;
  mode: string;
  weights: Record<string, number>;
  items: RecommendationItem[];
}

export interface IngestJob {
  job_id: string;
  filename: string;
  status: string;
  message: string | null;
  doc_id: string | null;
  title: string | null;
  state: string | null;
  predictor_mode: string | null;
  quality_flags: string[];
  graph_counts: Record<string, number> | null;
  source?: string;
  identifier?: string | null;
  stage_label?: string | null;
  progress?: number;
  detail?: string | null;
  created_at?: number | null;
  updated_at?: number | null;
}

// ---- Concept-level explorer ---------------------------------------------------------

export interface XNode {
  id: string;
  kind: "concept" | "paper";
  label: string;
  concept_type?: string;
  papers?: number;
  mentions?: number;
  year?: number | null;
  split?: string | null;
  has_title?: boolean;
}

export interface XEdge {
  id: string;
  kind: "relation" | "mention" | "citation";
  source: string;
  target: string;
  relation?: string;
  symmetric?: boolean;
  count?: number;
  papers?: number;
  paper_ids?: string[];
  best_score?: number | null;
  mean_score?: number;
  gold?: boolean;
}

export interface XGraph {
  center_id?: string | null;
  nodes: XNode[];
  edges: XEdge[];
  scope?: string;
  papers_in_scope?: number;
  relations_total?: number;
}

export interface ConceptRelation extends XEdge {
  source_label: string;
  target_label: string;
  source_type: string | null;
  target_type: string | null;
}

export interface ConceptDetail {
  concept: XNode;
  papers: Array<{ doc_id: string; title: string; has_title: boolean; year: number | null; split: string; mentions: number }>;
  relations: ConceptRelation[];
  examples: Array<{ text: string; mention: string; doc_id: string; paper: string }>;
  graph: XGraph;
}

export interface RelationInstance {
  relation_id: string;
  head: string;
  tail: string;
  head_label: string;
  tail_label: string;
  sentence: string;
  score: number | null;
  page: number | null;
  gold: boolean;
  model_version: string | null;
  doc_id: string;
  paper: string | null;
  split: string | null;
}

export interface RelationInstances {
  relation: string;
  symmetric: boolean;
  source: { id: string; name: string; type: string | null };
  target: { id: string; name: string; type: string | null };
  instances: RelationInstance[];
}

export interface ExploreSearch {
  query: string;
  concepts: Array<{ id: string; label: string; concept_type: string; papers: number }>;
  papers: Array<{ doc_id: string; title: string; year: number | null; split: string }>;
  authors: Array<{ id: string; name: string; paper_ids: string[] }>;
}

export interface ComparePayload {
  papers: Array<{ doc_id: string; title: string; year: number | null; split: string; authors: string[] }>;
  missing: string[];
  shared_concepts: Array<{
    id: string;
    label: string;
    concept_type: string;
    per_paper: Record<string, number>;
    papers: number;
    global_papers: number;
  }>;
  statements: ConceptRelation[] & Array<{ both_shared: boolean }>;
  citations: Array<{ from: string; to: string }>;
  shared_references: Array<{ title: string | null; year: number | null; cited_by: string[] }>;
  shared_authors: Array<{ name: string; papers: string[] }>;
  similarity: Array<{ a: string; b: string; semantic: number; lexical: number }>;
  graph: XGraph;
}
