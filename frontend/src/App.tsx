import { useCallback, useEffect, useState } from "react";
import { BookOpen, GitCompare, Network, Plus, Sparkles } from "lucide-react";
import { api } from "./api";
import type { HealthStatus } from "./types";
import { ExploreView, type ExploreFocus } from "./components/ExploreView";
import { PapersView } from "./components/PapersView";
import { CompareView } from "./components/CompareView";
import { DiscoverView } from "./components/DiscoverView";
import { AddPapersView } from "./components/AddPapersView";

export type Route =
  | { page: "explore"; focus?: ExploreFocus }
  | { page: "papers"; docId?: string | null }
  | { page: "compare"; docIds?: string[] }
  | { page: "discover"; docId?: string | null; query?: string }
  | { page: "add" };

export type Navigate = (route: Route) => void;

const TABS: Array<{ page: Route["page"]; label: string; icon: typeof Network; hint: string }> = [
  { page: "explore", label: "Explore", icon: Network, hint: "Browse concepts and how they relate" },
  { page: "papers", label: "Papers", icon: BookOpen, hint: "Your library of papers" },
  { page: "compare", label: "Compare", icon: GitCompare, hint: "What several papers have in common" },
  { page: "discover", label: "Discover", icon: Sparkles, hint: "Find related papers" },
  { page: "add", label: "Add papers", icon: Plus, hint: "Upload PDFs or add papers by ID" },
];

export function App() {
  const [route, setRoute] = useState<Route>({ page: "explore" });
  // A counter so pages can re-read focus requests even when the same target is asked twice.
  const [navKey, setNavKey] = useState(0);
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [healthChecked, setHealthChecked] = useState(false);
  const [userPapers, setUserPapers] = useState<number | null>(null);

  const refreshCounts = useCallback(async () => {
    try {
      const res = await api.listDocuments({ split: "inference", limit: 1 });
      setUserPapers(res.total);
    } catch {
      setUserPapers(0);
    }
  }, []);

  useEffect(() => {
    void refreshCounts();
    const check = () =>
      api
        .health()
        .then(setHealth)
        .catch(() => setHealth(null))
        .finally(() => setHealthChecked(true));
    void check();
    const timer = window.setInterval(check, 30000);
    return () => window.clearInterval(timer);
  }, [refreshCounts]);

  const navigate: Navigate = useCallback((next) => {
    setRoute(next);
    setNavKey((k) => k + 1);
    window.scrollTo({ top: 0 });
  }, []);

  const status = !healthChecked
    ? { cls: "wait", text: "Connecting…" }
    : !health
    ? { cls: "bad", text: "Server unreachable" }
    : !health.neo4j_connected
      ? { cls: "bad", text: "Graph database offline" }
      : { cls: "ok", text: "Connected" };

  return (
    <div className="app-shell">
      <header className="topbar">
        <button type="button" className="brand" onClick={() => navigate({ page: "explore" })}>
          <span className="brand-badge">
            <Network size={18} />
          </span>
          <span className="brand-text">
            <span className="brand-name">Research Knowledge Explorer</span>
            <span className="brand-sub">Concepts and relations extracted from scientific papers</span>
          </span>
        </button>

        <nav className="nav-tabs" aria-label="Main">
          {TABS.map(({ page, label, icon: Icon, hint }) => (
            <button
              key={page}
              type="button"
              title={hint}
              className={`nav-tab ${route.page === page ? "active" : ""} ${page === "add" ? "accent" : ""}`}
              onClick={() => navigate({ page } as Route)}
            >
              <Icon size={16} /> {label}
              {page === "papers" && userPapers !== null && userPapers > 0 && (
                <span className="nav-count">{userPapers}</span>
              )}
            </button>
          ))}
        </nav>

        <div className={`status ${status.cls}`} title={health ? `${health.indexed_documents} papers indexed for recommendations` : ""}>
          <span className="status-dot" /> {status.text}
        </div>
      </header>

      <main className={`main-content page-${route.page}`}>
        {route.page === "explore" && userPapers === null && <div className="page-loading">Loading…</div>}
        {route.page === "explore" && userPapers !== null && (
          <ExploreView
            key={`explore-${navKey}`}
            focus={route.focus ?? null}
            navigate={navigate}
            hasUserPapers={(userPapers ?? 0) > 0}
          />
        )}
        {route.page === "papers" && <PapersView key={`papers-${navKey}`} initialDocId={route.docId ?? null} navigate={navigate} />}
        {route.page === "compare" && <CompareView key={`compare-${navKey}`} initialDocIds={route.docIds ?? []} navigate={navigate} />}
        {route.page === "discover" && (
          <DiscoverView key={`discover-${navKey}`} initialDocId={route.docId ?? null} initialQuery={route.query} navigate={navigate} />
        )}
        {route.page === "add" && (
          <AddPapersView navigate={navigate} openAlexConfigured={Boolean(health?.openalex_configured)} onPapersChanged={refreshCounts} />
        )}
      </main>
    </div>
  );
}

export default App;
