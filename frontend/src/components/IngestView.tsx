import { useEffect, useRef, useState } from "react";
import { AlertTriangle, CheckCircle2, FileUp, Loader2, Network } from "lucide-react";
import { api } from "../api";
import type { IngestJob } from "../types";

const MAX_BYTES = 20 * 1024 * 1024;

interface IngestViewProps {
  onExploreGraph: (docId: string) => void;
  onOpenDocument: (docId: string) => void;
}

export function IngestView({ onExploreGraph, onOpenDocument }: IngestViewProps) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [noOpenAlex, setNoOpenAlex] = useState(false);
  const [job, setJob] = useState<IngestJob | null>(null);
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  function pickFile(file: File | null) {
    setError(null);
    if (!file) return;
    if (!file.name.toLowerCase().endsWith(".pdf")) {
      setError("Veuillez sélectionner un fichier PDF (.pdf).");
      return;
    }
    if (file.size > MAX_BYTES) {
      setError("Le fichier dépasse la limite maximale de 20 Mo.");
      return;
    }
    setSelectedFile(file);
  }

  async function handleUpload() {
    if (!selectedFile) return;
    setUploading(true);
    setError(null);
    try {
      const created = await api.ingestPdf(selectedFile, noOpenAlex);
      setJob(created);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Échec de l'envoi du PDF");
    } finally {
      setUploading(false);
    }
  }

  useEffect(() => {
    if (!job) return;
    const terminal = ["done", "failed", "scanned_suspected"];
    if (terminal.includes(job.status)) return;

    const timer = window.setInterval(async () => {
      try {
        const updated = await api.getIngestJob(job.job_id);
        setJob(updated);
      } catch {
        // ignore transient poll error
      }
    }, 1500);
    return () => window.clearInterval(timer);
  }, [job]);

  return (
    <div style={{ maxWidth: 760, margin: "0 auto" }} className="stack">
      <div className="card stack">
        <h2 className="section-title">Ingestion d'un nouvel article PDF</h2>
        <p className="muted" style={{ margin: 0 }}>
          Pipeline complet : GROBID (TEI, sections clés) → SciBERT NER & RE → OpenAlex → Résolution d'entités →
          Chargement Neo4j + mise à jour de l'index de recommandation.
        </p>

        <div
          className="dropzone"
          onClick={() => fileInputRef.current?.click()}
          onDragOver={(e) => e.preventDefault()}
          onDrop={(e) => {
            e.preventDefault();
            pickFile(e.dataTransfer.files?.[0] ?? null);
          }}
        >
          <input
            ref={fileInputRef}
            type="file"
            accept=".pdf,application/pdf"
            style={{ display: "none" }}
            onChange={(e) => pickFile(e.target.files?.[0] ?? null)}
          />
          <FileUp size={30} color="#2563eb" />
          <div style={{ fontWeight: 600, marginTop: 8 }}>
            {selectedFile
              ? `${selectedFile.name} (${(selectedFile.size / (1024 * 1024)).toFixed(2)} Mo)`
              : "Cliquez ou glissez-déposez un fichier PDF ici (max 20 Mo)"}
          </div>
        </div>

        <label className="row" style={{ fontSize: 13, cursor: "pointer" }}>
          <input
            type="checkbox"
            checked={noOpenAlex}
            onChange={(e) => setNoOpenAlex(e.target.checked)}
          />
          Exécuter sans appel OpenAlex (<code>--no-openalex</code>, métadonnées GROBID uniquement)
        </label>

        {error && <div className="error-banner">{error}</div>}

        <button
          className="btn primary"
          onClick={() => void handleUpload()}
          disabled={!selectedFile || uploading}
        >
          {uploading ? <Loader2 size={15} /> : <FileUp size={15} />} Lancer l'ingestion
        </button>
      </div>

      {job && (
        <div className="card stack">
          <div className="row" style={{ justifyContent: "space-between" }}>
            <div style={{ fontWeight: 700 }}>{job.filename}</div>
            <span
              className={`pill ${
                job.status === "done"
                  ? "ok"
                  : job.status === "failed" || job.status === "scanned_suspected"
                    ? "warn"
                    : "info"
              }`}
            >
              {job.status}
            </span>
          </div>
          <div className="muted">{job.message}</div>
          {job.title && (
            <div>
              <strong>Titre détecté :</strong> {job.title}
            </div>
          )}
          {job.predictor_mode && (
            <div className="muted">Modèles utilisés : {job.predictor_mode}</div>
          )}
          {job.quality_flags.length > 0 && (
            <div className="row" style={{ flexWrap: "wrap" }}>
              {job.quality_flags.map((flag) => (
                <span key={flag} className="pill warn">
                  <AlertTriangle size={12} /> {flag}
                </span>
              ))}
            </div>
          )}
          {job.graph_counts && (
            <div className="row" style={{ flexWrap: "wrap" }}>
              <span className="pill ok">
                <CheckCircle2 size={13} /> {job.graph_counts.sentences} phrases
              </span>
              <span className="pill ok">{job.graph_counts.entities} entités</span>
              <span className="pill ok">{job.graph_counts.relations} relations</span>
              <span className="pill ok">{job.graph_counts.cites} citations</span>
            </div>
          )}
          {job.status === "done" && job.doc_id && (
            <div className="row">
              <button className="btn" onClick={() => onOpenDocument(job.doc_id!)}>
                Voir la fiche document
              </button>
              <button className="btn primary" onClick={() => onExploreGraph(job.doc_id!)}>
                <Network size={15} /> Ouvrir dans le graphe
              </button>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
