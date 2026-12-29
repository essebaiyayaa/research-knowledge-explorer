import type { ReactNode } from "react";
import { Loader2 } from "lucide-react";
import { conceptType, percent, relationInfo, splitEvidence } from "../labels";

export function TypeDot({ type, size = 10 }: { type?: string | null; size?: number }) {
  return <span className="type-dot" style={{ background: conceptType(type).color, width: size, height: size }} />;
}

export function ConceptChip({
  label,
  type,
  count,
  onClick,
  title,
}: {
  label: string;
  type?: string | null;
  count?: number;
  onClick?: () => void;
  title?: string;
}) {
  const info = conceptType(type);
  return (
    <button
      type="button"
      className={`chip ${onClick ? "clickable" : ""}`}
      onClick={onClick}
      title={title ?? `${info.name}${onClick ? " · click to explore" : ""}`}
      disabled={!onClick}
    >
      <TypeDot type={type} />
      <span className="chip-label">{label}</span>
      {count !== undefined && <span className="chip-count">{count}</span>}
    </button>
  );
}

export function RelationPill({ code }: { code: string }) {
  const info = relationInfo(code);
  return (
    <span className="relation-pill" style={{ color: info.color, borderColor: info.color }}>
      {info.short}
    </span>
  );
}

/** "BERT  is used for  named entity recognition" with clickable ends. */
export function RelationSentence({
  head,
  headType,
  tail,
  tailType,
  relation,
  onHead,
  onTail,
}: {
  head: string;
  headType?: string | null;
  tail: string;
  tailType?: string | null;
  relation: string;
  onHead?: () => void;
  onTail?: () => void;
}) {
  const info = relationInfo(relation);
  return (
    <span className="relation-sentence">
      <ConceptChip label={head} type={headType} onClick={onHead} />
      <span className="relation-verb" style={{ color: info.color }}>
        {info.phrase}
      </span>
      <ConceptChip label={tail} type={tailType} onClick={onTail} />
    </span>
  );
}

export function Evidence({ sentence, head, tail }: { sentence: string; head: string; tail: string }) {
  const parts = splitEvidence(sentence, head, tail);
  return (
    <blockquote className="evidence">
      {parts.map((p, i) =>
        p.role ? (
          <mark key={i} className={p.role === "head" ? "mark-head" : "mark-tail"}>
            {p.text}
          </mark>
        ) : (
          <span key={i}>{p.text}</span>
        )
      )}
    </blockquote>
  );
}

export function Confidence({ score }: { score: number | null | undefined }) {
  if (score === null || score === undefined) return null;
  const level = score >= 0.9 ? "high" : score >= 0.7 ? "mid" : "low";
  return (
    <span className={`confidence ${level}`} title="How sure the model is about this relation">
      <span className="confidence-bar">
        <span style={{ width: `${Math.round(score * 100)}%` }} />
      </span>
      {percent(score)} sure
    </span>
  );
}

export function Spinner({ label }: { label?: string }) {
  return (
    <div className="spinner">
      <Loader2 size={18} className="spin" />
      {label && <span>{label}</span>}
    </div>
  );
}

export function EmptyState({
  icon,
  title,
  children,
  action,
}: {
  icon?: ReactNode;
  title: string;
  children?: ReactNode;
  action?: ReactNode;
}) {
  return (
    <div className="empty-state">
      {icon && <div className="empty-icon">{icon}</div>}
      <h3>{title}</h3>
      {children && <div className="empty-body">{children}</div>}
      {action && <div className="empty-action">{action}</div>}
    </div>
  );
}

export function ErrorBanner({ message, onRetry }: { message: string; onRetry?: () => void }) {
  return (
    <div className="error-banner">
      <span>{message}</span>
      {onRetry && (
        <button type="button" className="btn small" onClick={onRetry}>
          Try again
        </button>
      )}
    </div>
  );
}

export function Section({ title, children, extra }: { title: string; children: ReactNode; extra?: ReactNode }) {
  return (
    <section className="panel-section">
      <div className="panel-section-head">
        <h4>{title}</h4>
        {extra}
      </div>
      {children}
    </section>
  );
}
