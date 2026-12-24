import { useState } from "react";
import { BookOpen, FileUp, Network, Sparkles } from "lucide-react";
import { DocumentsView } from "./components/DocumentsView";
import { GraphExplorer } from "./components/GraphExplorer";
import { IngestView } from "./components/IngestView";
import { RecommenderView } from "./components/RecommenderView";

type TabId = "graph" | "documents" | "recommend" | "ingest";

export function App() {
  const [tab, setTab] = useState<TabId>("graph");
  const [graphFocusId, setGraphFocusId] = useState<string | null>(null);
  const [selectedDocId, setSelectedDocId] = useState<string | null>(null);
  const [recommendDocId, setRecommendDocId] = useState<string | null>(null);

  function openInGraph(nodeId: string) {
    setGraphFocusId(nodeId);
    setTab("graph");
  }

  function openDocument(docId: string) {
    setSelectedDocId(docId);
    setTab("documents");
  }

  function openRecommend(docId: string) {
    setRecommendDocId(docId);
    setTab("recommend");
  }

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <div className="brand-badge">
            <Network size={18} />
          </div>
          <span>Research Knowledge Explorer</span>
        </div>

        <nav className="nav-tabs">
          <button
            className={`nav-tab ${tab === "graph" ? "active" : ""}`}
            onClick={() => setTab("graph")}
          >
            <Network size={16} /> Explorateur Graphe
          </button>
          <button
            className={`nav-tab ${tab === "documents" ? "active" : ""}`}
            onClick={() => setTab("documents")}
          >
            <BookOpen size={16} /> Documents
          </button>
          <button
            className={`nav-tab ${tab === "recommend" ? "active" : ""}`}
            onClick={() => setTab("recommend")}
          >
            <Sparkles size={16} /> Recommandations
          </button>
          <button
            className={`nav-tab ${tab === "ingest" ? "active" : ""}`}
            onClick={() => setTab("ingest")}
          >
            <FileUp size={16} /> Ingestion PDF
          </button>
        </nav>
      </header>

      <main className="main-content">
        {tab === "graph" && (
          <GraphExplorer initialFocusId={graphFocusId} onOpenDocument={openDocument} />
        )}
        {tab === "documents" && (
          <DocumentsView
            selectedDocId={selectedDocId}
            onSelectDoc={setSelectedDocId}
            onExploreGraph={openInGraph}
            onRecommendDoc={openRecommend}
          />
        )}
        {tab === "recommend" && (
          <RecommenderView
            initialDocId={recommendDocId}
            onExploreGraph={openInGraph}
            onOpenDocument={openDocument}
          />
        )}
        {tab === "ingest" && (
          <IngestView onExploreGraph={openInGraph} onOpenDocument={openDocument} />
        )}
      </main>
    </div>
  );
}

export default App;
