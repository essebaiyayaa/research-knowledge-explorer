// Human-readable names for everything the backend stores with internal codes.
// Nothing in the UI should show a raw code (USED_FOR, OtherTerm, inference, ...).

export type RelationCode =
  | "USED_FOR"
  | "EVALUATE_FOR"
  | "PART_OF"
  | "HYPONYM_OF"
  | "FEATURE_OF"
  | "COMPARE"
  | "CONJUNCTION";

export interface RelationInfo {
  code: RelationCode;
  /** Short edge label, read as "A <label> B". */
  short: string;
  /** Verb phrase for full sentences: "A is used for B". */
  phrase: string;
  /** What the relation means, for the filter tooltip. */
  description: string;
  color: string;
  symmetric: boolean;
  key: boolean;
}

export const RELATIONS: RelationInfo[] = [
  {
    code: "USED_FOR",
    short: "used for",
    phrase: "is used for",
    description: "A method, tool or resource applied to a task or goal.",
    color: "#2563eb",
    symmetric: false,
    key: true,
  },
  {
    code: "EVALUATE_FOR",
    short: "evaluates",
    phrase: "is used to evaluate",
    description: "A metric or dataset used to measure how well something works.",
    color: "#d97706",
    symmetric: false,
    key: true,
  },
  {
    code: "PART_OF",
    short: "part of",
    phrase: "is part of",
    description: "A component of a larger method, system or resource.",
    color: "#059669",
    symmetric: false,
    key: false,
  },
  {
    code: "HYPONYM_OF",
    short: "type of",
    phrase: "is a type of",
    description: "A more specific kind of something (e.g. BERT is a type of language model).",
    color: "#7c3aed",
    symmetric: false,
    key: false,
  },
  {
    code: "FEATURE_OF",
    short: "feature of",
    phrase: "is a feature of",
    description: "A property or characteristic of something.",
    color: "#db2777",
    symmetric: false,
    key: false,
  },
  {
    code: "COMPARE",
    short: "compared with",
    phrase: "is compared with",
    description: "Two things the paper compares against each other.",
    color: "#0891b2",
    symmetric: true,
    key: false,
  },
  {
    code: "CONJUNCTION",
    short: "together with",
    phrase: "is mentioned together with",
    description: "Two things listed together (“A and B”). Very frequent and rarely informative, so hidden by default.",
    color: "#94a3b8",
    symmetric: true,
    key: false,
  },
];

export const RELATION_BY_CODE: Record<string, RelationInfo> = Object.fromEntries(RELATIONS.map((r) => [r.code, r]));

export const KEY_RELATIONS: RelationCode[] = RELATIONS.filter((r) => r.key).map((r) => r.code);
export const DEFAULT_RELATIONS: RelationCode[] = RELATIONS.filter((r) => r.code !== "CONJUNCTION").map((r) => r.code);

export function relationInfo(code: string | null | undefined): RelationInfo {
  return (
    RELATION_BY_CODE[code ?? ""] ?? {
      code: "USED_FOR",
      short: "related to",
      phrase: "is related to",
      description: "",
      color: "#64748b",
      symmetric: false,
      key: false,
    }
  );
}

export interface ConceptTypeInfo {
  code: string;
  name: string;
  plural: string;
  color: string;
  description: string;
}

export const CONCEPT_TYPES: ConceptTypeInfo[] = [
  { code: "Method", name: "Method", plural: "Methods", color: "#16a34a", description: "Models, algorithms, techniques and tools." },
  { code: "Task", name: "Task", plural: "Tasks", color: "#9333ea", description: "Problems or goals being addressed." },
  { code: "Dataset", name: "Data", plural: "Data", color: "#ea580c", description: "Datasets, corpora and other material." },
  { code: "Metric", name: "Metric", plural: "Metrics", color: "#e11d48", description: "Evaluation measures (accuracy, F1, …)." },
  { code: "OtherTerm", name: "Other term", plural: "Other terms", color: "#64748b", description: "Other scientific terms." },
];

const TYPE_BY_CODE: Record<string, ConceptTypeInfo> = Object.fromEntries(CONCEPT_TYPES.map((t) => [t.code, t]));

export function conceptType(code: string | null | undefined): ConceptTypeInfo {
  return TYPE_BY_CODE[code ?? ""] ?? TYPE_BY_CODE.OtherTerm;
}

export const PAPER_COLOR = "#1e293b";

export type Scope = "uploaded" | "benchmark" | "all";

export const SCOPES: Array<{ code: Scope; name: string; description: string }> = [
  { code: "uploaded", name: "My papers", description: "Papers you added as PDFs or by ID." },
  { code: "benchmark", name: "SciERC abstracts", description: "500 annotated abstracts from the SciERC benchmark (human annotations)." },
  { code: "all", name: "Everything", description: "Your papers and the benchmark abstracts together." },
];

export function sourceName(split: string | null | undefined): string {
  if (split === "inference") return "My papers";
  if (split === "train" || split === "dev" || split === "test") return "SciERC abstract";
  return "Paper";
}

export function isUserPaper(split: string | null | undefined): boolean {
  return split === "inference";
}

export const QUALITY_FLAGS: Record<string, { label: string; detail: string; serious: boolean }> = {
  abstract_empty: {
    label: "No abstract found",
    detail: "The PDF reader could not find an abstract, so recommendations rely on the body text.",
    serious: true,
  },
  few_references: {
    label: "Few references detected",
    detail: "Only a few references were read from the bibliography; citation links may be incomplete.",
    serious: true,
  },
  ocr_noise_suspected: {
    label: "Possible scanning errors",
    detail: "The text looks like it came from a scan; some words may be garbled.",
    serious: true,
  },
  figure_titles_as_sections: {
    label: "Figure captions read as headings",
    detail: "Some figure or table captions were taken for section titles. This rarely affects results.",
    serious: false,
  },
};

export function qualityFlag(code: string) {
  return QUALITY_FLAGS[code] ?? { label: code.replace(/_/g, " "), detail: "", serious: false };
}

export function percent(score: number | null | undefined): string {
  if (score === null || score === undefined) return "–";
  return `${Math.round(score * 100)}%`;
}

export function modelName(version: string | null | undefined, gold?: boolean): string {
  if (gold) return "Human annotation (SciERC)";
  if (!version) return "Extraction model";
  if (version.startsWith("scibert")) return "SciBERT model";
  if (version.includes("crf") || version.includes("logistic")) return "Baseline model";
  return "Extraction model";
}

/** "We use BERT for NER" with the two entity mentions marked. */
export function splitEvidence(sentence: string, head: string, tail: string): Array<{ text: string; role: "head" | "tail" | null }> {
  if (!sentence) return [];
  const terms = [
    { text: head, role: "head" as const },
    { text: tail, role: "tail" as const },
  ].filter((t) => t.text && t.text.trim().length > 0);
  if (!terms.length) return [{ text: sentence, role: null }];
  const escape = (s: string) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&").replace(/\s+/g, "\\s*");
  const pattern = new RegExp(`(${terms.map((t) => escape(t.text)).sort((a, b) => b.length - a.length).join("|")})`, "gi");
  const parts = sentence.split(pattern);
  const norm = (s: string) => s.toLowerCase().replace(/\s+/g, "");
  return parts
    .filter((p) => p !== "")
    .map((p) => {
      const n = norm(p);
      if (head && n === norm(head)) return { text: p, role: "head" as const };
      if (tail && n === norm(tail)) return { text: p, role: "tail" as const };
      return { text: p, role: null };
    });
}

export function truncate(text: string, max: number): string {
  return text.length > max ? `${text.slice(0, max - 1)}…` : text;
}

const GENERIC = new Set([
  "-", "approach", "approaches", "algorithm", "algorithms", "framework", "frameworks", "it", "its", "they", "them",
  "this", "that", "these", "those", "which", "one", "ones", "method", "methods", "model", "models", "system",
  "systems", "technique", "techniques", "task", "tasks", "problem", "problems", "work", "paper", "papers",
  "result", "results", "data", "dataset", "datasets", "tool", "tools", "performance", "evaluation", "information",
  "features", "feature", "set", "sets", "baseline", "baselines", "architecture", "architectures",
]);

/** Undo tokenizer spacing ("SCIB - ERT" -> "SCIB-ERT") and strip stray symbols around entity text. */
export function cleanLabel(text: string | null | undefined): string {
  if (!text) return "";
  let out = text.trim();
  out = out.replace(/\s*-\s*/g, "-").replace(/\(\s+/g, "(").replace(/\s+\)/g, ")");
  out = out.replace(/\s+([,.;:%])/g, "$1").replace(/\s*\/\s*/g, "/").replace(/\s{2,}/g, " ");
  out = out.replace(/^[\s#*\-–—•.,;:]+/, "").replace(/[\s\-–—,;:]+$/, "");
  // Drop an unmatched opening bracket at the end ("context learning (ICL" -> "context learning (ICL)").
  const opens = (out.match(/\(/g) ?? []).length;
  const closes = (out.match(/\)/g) ?? []).length;
  if (opens > closes) out = `${out})`;
  return out;
}

export function isInformative(text: string | null | undefined): boolean {
  const t = cleanLabel(text);
  return t.length >= 2 && /[a-z]/i.test(t) && !GENERIC.has(t.toLowerCase());
}
