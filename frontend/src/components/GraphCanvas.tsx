import { forwardRef, useEffect, useImperativeHandle, useRef, useState } from "react";
import cytoscape, { type Core, type ElementDefinition } from "cytoscape";
import fcose from "cytoscape-fcose";
import { PAPER_COLOR, conceptType, relationInfo, truncate } from "../labels";
import type { XEdge, XGraph, XNode } from "../types";

cytoscape.use(fcose);

export type Selection = { type: "node"; node: XNode } | { type: "edge"; edge: XEdge } | null;

export interface GraphCanvasHandle {
  fit: () => void;
  relayout: () => void;
  zoom: (factor: number) => void;
  png: () => string | null;
}

interface GraphCanvasProps {
  graph: XGraph;
  selectedId?: string | null;
  onSelect: (selection: Selection) => void;
  onExpand?: (node: XNode) => void;
  /** Show relation names on every edge (otherwise only on hover / selection). */
  alwaysShowEdgeLabels?: boolean;
}

function nodeSize(node: XNode): number {
  if (node.kind === "paper") return 34;
  const papers = Math.max(1, node.papers ?? 1);
  const mentions = Math.max(1, node.mentions ?? 1);
  return Math.min(64, 20 + 9 * Math.log2(papers) + 3 * Math.log2(mentions));
}

function toElements(graph: XGraph): ElementDefinition[] {
  const ids = new Set(graph.nodes.map((n) => n.id));
  const nodes: ElementDefinition[] = graph.nodes.map((n) => ({
    group: "nodes",
    data: {
      id: n.id,
      label: n.kind === "paper" ? truncate(n.label, 42) : truncate(n.label, 30),
      kind: n.kind,
      color: n.kind === "paper" ? PAPER_COLOR : conceptType(n.concept_type).color,
      size: nodeSize(n),
      raw: n,
    },
  }));
  const edges: ElementDefinition[] = graph.edges
    .filter((e) => ids.has(e.source) && ids.has(e.target))
    .map((e) => {
      const info = e.kind === "relation" ? relationInfo(e.relation) : null;
      const count = e.count ?? 1;
      return {
        group: "edges",
        data: {
          id: e.id,
          source: e.source,
          target: e.target,
          kind: e.kind,
          label: info ? info.short : "",
          color: info ? info.color : e.kind === "citation" ? "#334155" : "#cbd5e1",
          width: info ? Math.min(7, 1.6 + 1.4 * Math.log2(count + (e.papers ?? 1))) : e.kind === "citation" ? 2 : 1,
          arrow: info ? (info.symmetric ? "none" : "triangle") : e.kind === "citation" ? "triangle" : "none",
          raw: e,
        },
      };
    });
  return [...nodes, ...edges];
}

export const GraphCanvas = forwardRef<GraphCanvasHandle, GraphCanvasProps>(function GraphCanvas(
  { graph, selectedId, onSelect, onExpand, alwaysShowEdgeLabels = false },
  ref
) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const cyRef = useRef<Core | null>(null);
  const onSelectRef = useRef(onSelect);
  const onExpandRef = useRef(onExpand);
  const [tooltip, setTooltip] = useState<{ x: number; y: number; text: string; sub: string } | null>(null);
  onSelectRef.current = onSelect;
  onExpandRef.current = onExpand;

  function runLayout(randomize: boolean) {
    const cy = cyRef.current;
    if (!cy || cy.nodes().length === 0) return;
    cy.layout({
      name: "fcose",
      quality: "proof",
      randomize,
      animate: !randomize,
      animationDuration: 450,
      fit: true,
      padding: 40,
      nodeSeparation: 110,
      idealEdgeLength: (edge: cytoscape.EdgeSingular) => (edge.data("kind") === "mention" ? 160 : 115),
      edgeElasticity: (edge: cytoscape.EdgeSingular) => (edge.data("kind") === "mention" ? 0.05 : 0.45),
      nodeRepulsion: () => 12000,
      gravity: 0.35,
      gravityRangeCompound: 1.5,
      numIter: 3000,
      tile: true,
      tilingPaddingVertical: 30,
      tilingPaddingHorizontal: 30,
    } as cytoscape.LayoutOptions).run();
  }

  useImperativeHandle(ref, () => ({
    fit: () => cyRef.current?.animate({ fit: { eles: cyRef.current.elements(), padding: 40 }, duration: 300 }),
    relayout: () => runLayout(true),
    zoom: (factor: number) => {
      const cy = cyRef.current;
      if (!cy) return;
      cy.animate({
        zoom: { level: cy.zoom() * factor, renderedPosition: { x: cy.width() / 2, y: cy.height() / 2 } },
        duration: 150,
      });
    },
    png: () => cyRef.current?.png({ full: true, scale: 2, bg: "#ffffff" }) ?? null,
  }));

  // Create the Cytoscape instance once.
  useEffect(() => {
    if (!containerRef.current) return;
    const cy = cytoscape({
      container: containerRef.current,
      wheelSensitivity: 0.25,
      minZoom: 0.15,
      maxZoom: 3,
      style: [
        {
          selector: "node",
          style: {
            "background-color": "data(color)",
            width: "data(size)",
            height: "data(size)",
            label: "data(label)",
            "font-size": 11,
            "font-weight": 600,
            color: "#0f172a",
            "text-valign": "bottom",
            "text-margin-y": 5,
            "text-wrap": "wrap",
            "text-max-width": "120px",
            "min-zoomed-font-size": 7,
            "text-outline-color": "#ffffff",
            "text-outline-width": 3,
            "border-width": 2,
            "border-color": "#ffffff",
            "transition-property": "opacity",
            "transition-duration": 150,
          },
        },
        {
          selector: 'node[kind = "paper"]',
          style: {
            shape: "round-rectangle",
            width: 30,
            height: 38,
            "font-size": 11,
            "font-weight": 700,
            color: "#1e293b",
            "text-max-width": "160px",
            "border-color": "#94a3b8",
          },
        },
        {
          selector: "edge",
          style: {
            width: "data(width)",
            "line-color": "data(color)",
            "target-arrow-color": "data(color)",
            "target-arrow-shape": "data(arrow)" as unknown as cytoscape.Css.ArrowShape,
            "arrow-scale": 1.1,
            "curve-style": "bezier",
            opacity: 0.85,
            "font-size": 11,
            "font-weight": 600,
            color: "#334155",
            "text-rotation": "autorotate",
            "text-background-color": "#ffffff",
            "text-background-opacity": 0.9,
            "text-background-padding": "2px",
            "text-background-shape": "roundrectangle",
            "transition-property": "opacity",
            "transition-duration": 150,
          },
        },
        { selector: 'edge[kind = "mention"]', style: { "line-style": "dashed", "line-dash-pattern": [4, 4], opacity: 0.6 } },
        { selector: 'edge[kind = "citation"]', style: { "line-style": "dashed", width: 2.5 } },
        { selector: "edge.show-label, edge:selected", style: { label: "data(label)" } },
        { selector: ".faded", style: { opacity: 0.12 } },
        { selector: "edge.highlight", style: { opacity: 1, label: "data(label)", "z-index": 10 } },
        { selector: "node.highlight", style: { "border-color": "#0f172a", "border-width": 2 } },
        {
          selector: "node:selected, node.selected",
          style: { "border-color": "#2563eb", "border-width": 4, "overlay-opacity": 0 },
        },
        { selector: "edge:selected, edge.selected", style: { width: 6, opacity: 1, "z-index": 20 } },
      ],
    });

    cy.on("tap", "node", (evt) => onSelectRef.current({ type: "node", node: evt.target.data("raw") as XNode }));
    cy.on("tap", "edge", (evt) => {
      const raw = evt.target.data("raw") as XEdge;
      if (raw.kind === "relation") onSelectRef.current({ type: "edge", edge: raw });
    });
    cy.on("tap", (evt) => {
      if (evt.target === cy) onSelectRef.current(null);
    });
    cy.on("dbltap", "node", (evt) => onExpandRef.current?.(evt.target.data("raw") as XNode));

    cy.on("mouseover", "node", (evt) => {
      const node = evt.target;
      const hood = node.closedNeighborhood();
      cy.elements().not(hood).addClass("faded");
      hood.edges().addClass("highlight");
      const raw = node.data("raw") as XNode;
      const pos = node.renderedPosition();
      const sub =
        raw.kind === "paper"
          ? [raw.year, "Paper · double-click to show its concepts"].filter(Boolean).join(" · ")
          : `${conceptType(raw.concept_type).name} · in ${raw.papers ?? 0} paper${raw.papers === 1 ? "" : "s"} · double-click to expand`;
      setTooltip({ x: pos.x, y: pos.y - (node.data("size") as number) / 2 - 8, text: raw.label, sub });
    });
    cy.on("mouseout", "node", () => {
      cy.elements().removeClass("faded highlight");
      setTooltip(null);
    });
    cy.on("mouseover", "edge", (evt) => {
      const edge = evt.target;
      if (edge.data("kind") !== "relation") return;
      edge.addClass("highlight");
      const raw = edge.data("raw") as XEdge;
      const mid = edge.renderedMidpoint();
      const info = relationInfo(raw.relation);
      const s = edge.source().data("raw") as XNode;
      const t = edge.target().data("raw") as XNode;
      setTooltip({
        x: mid.x,
        y: mid.y - 10,
        text: `${s.label} ${info.phrase} ${t.label}`,
        sub: `${raw.count ?? 1} sentence${raw.count === 1 ? "" : "s"} · ${raw.papers ?? 1} paper${raw.papers === 1 ? "" : "s"} · click for evidence`,
      });
    });
    cy.on("mouseout", "edge", (evt) => {
      evt.target.removeClass("highlight");
      setTooltip(null);
    });
    cy.on("pan zoom", () => setTooltip(null));

    cyRef.current = cy;
    if (import.meta.env.DEV) (window as unknown as { __cy?: Core }).__cy = cy;
    return () => {
      cy.destroy();
      cyRef.current = null;
    };
  }, []);

  // Sync elements with the graph prop: keep existing positions, place new nodes near their neighbours.
  useEffect(() => {
    const cy = cyRef.current;
    if (!cy) return;
    const elements = toElements(graph);
    const wanted = new Set(elements.map((e) => e.data.id as string));
    const hadNodes = cy.nodes().length > 0;
    const existing = new Set(cy.elements().map((e) => e.id()));

    cy.batch(() => {
      cy.elements().forEach((el) => {
        if (!wanted.has(el.id())) el.remove();
      });
      const toAdd = elements.filter((e) => !existing.has(e.data.id as string));
      const added = cy.add(toAdd);
      // New nodes start next to an existing neighbour so the animated layout is calm.
      added.nodes().forEach((n) => {
        const anchor = n.neighborhood("node").filter((m) => !added.contains(m)).first() as cytoscape.NodeSingular;
        if (anchor && anchor.length) {
          const p = anchor.position();
          n.position({ x: p.x + (Math.random() - 0.5) * 80, y: p.y + (Math.random() - 0.5) * 80 });
        }
      });
      // Refresh data of kept elements (counts may change with filters).
      for (const e of elements) {
        const el = cy.getElementById(e.data.id as string);
        if (el.length && existing.has(e.data.id as string)) el.data(e.data);
      }
    });

    const structureChanged =
      elements.length !== existing.size || elements.some((e) => !existing.has(e.data.id as string));
    // Lay out from scratch when the graph was replaced (few nodes kept), otherwise animate
    // from the current positions so expansions and filter changes stay calm.
    const keptNodes = elements.filter((e) => e.group === "nodes" && existing.has(e.data.id as string)).length;
    const totalNodes = elements.filter((e) => e.group === "nodes").length;
    const replaced = !hadNodes || keptNodes < Math.max(2, totalNodes * 0.4);
    if (structureChanged) runLayout(replaced);
  }, [graph]);

  // Edge labels everywhere or on hover only.
  useEffect(() => {
    const cy = cyRef.current;
    if (!cy) return;
    cy.edges('[kind = "relation"]').toggleClass("show-label", alwaysShowEdgeLabels);
  }, [alwaysShowEdgeLabels, graph]);

  // Reflect the selection from outside (e.g. clicking a concept in the side panel).
  useEffect(() => {
    const cy = cyRef.current;
    if (!cy) return;
    cy.elements().removeClass("selected");
    if (selectedId) {
      const el = cy.getElementById(selectedId);
      if (el.length) {
        el.addClass("selected");
        if (el.isNode()) {
          cy.animate({ center: { eles: el }, duration: 300 });
        }
      }
    }
  }, [selectedId, graph]);

  return (
    <div className="graph-canvas-wrap">
      <div ref={containerRef} className="graph-canvas" />
      {tooltip && (
        <div className="graph-tooltip" style={{ left: tooltip.x, top: tooltip.y }}>
          <div className="graph-tooltip-title">{tooltip.text}</div>
          <div className="graph-tooltip-sub">{tooltip.sub}</div>
        </div>
      )}
    </div>
  );
});
