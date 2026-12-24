export interface HealthStatus {
  status: string;
  neo4j_connected: boolean;
  grobid_alive: boolean;
  grobid_url: string;
  predictor_mode: string;
  recommender_loaded: boolean;
  indexed_documents: number;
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
}
