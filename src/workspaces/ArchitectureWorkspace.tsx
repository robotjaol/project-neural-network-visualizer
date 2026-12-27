import React, { useMemo, useRef, useState } from 'react';
import * as Dialog from '@radix-ui/react-dialog';
import { toast } from 'sonner';
import {
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  Copy,
  Download,
  Link2,
  Plus,
  Search,
  Trash2,
  Unlink,
} from 'lucide-react';
import type {
  ComputationalGraph,
  HotSwapImpact,
  LayerNode,
  LayerType,
  ModelSummary,
} from '../domain/types';
import {
  ADDABLE_LAYER_TYPES,
  LAYER_REGISTRY,
} from '../engine/layers';
import {
  analyzeArchitectureChange,
  buildSequentialEdges,
  validateAndInferGraph,
} from '../engine/graph';
import { formatShape } from '../engine/tensor';
import { downloadDiagramPng } from '../visualizations/exportDiagramPng';
import { Button } from '../components/ui/Button';
import { LoadingSpinner } from '../components/ui/Skeleton';
import { SwitchField } from '../components/ui/ControlField';

interface ArchitectureWorkspaceProps {
  graph: ComputationalGraph;
  theme: 'light' | 'dark';
  onApplyGraph: (nextGraph: ComputationalGraph, preserveWeights: boolean) => void;
}

export function ArchitectureWorkspace({
  graph,
  theme,
  onApplyGraph,
}: ArchitectureWorkspaceProps) {
  const [draft, setDraft] = useState<ComputationalGraph>(() => JSON.parse(JSON.stringify(graph)));
  const [selectedId, setSelectedId] = useState<string>(graph.nodes[1]?.id ?? graph.nodes[0]?.id ?? '');
  const [layerQuery, setLayerQuery] = useState('');
  const [connectSourceId, setConnectSourceId] = useState<string | null>(null);
  const [exportingPng, setExportingPng] = useState(false);
  const [pendingImpact, setPendingImpact] = useState<{
    impact: HotSwapImpact;
    nextGraph: ComputationalGraph;
  } | null>(null);
  const dragRef = useRef<{ nodeId: string; offsetX: number; offsetY: number } | null>(null);

  const { graph: inferredDraft, summary } = useMemo(
    () => validateAndInferGraph(draft),
    [draft]
  );

  const hasUnsavedChanges = useMemo(
    () => JSON.stringify(graph.nodes.map((n) => ({ id: n.id, type: n.type, params: n.params, name: n.name }))) !==
          JSON.stringify(draft.nodes.map((n) => ({ id: n.id, type: n.type, params: n.params, name: n.name }))) ||
          JSON.stringify(graph.edges) !== JSON.stringify(draft.edges),
    [graph, draft]
  );

  const selectedNode = useMemo(
    () => inferredDraft.nodes.find((n) => n.id === selectedId) ?? null,
    [inferredDraft.nodes, selectedId]
  );

  const filteredLayerTypes = useMemo(
    () =>
      ADDABLE_LAYER_TYPES.filter((t) => {
        const plugin = LAYER_REGISTRY[t];
        const q = layerQuery.trim().toLowerCase();
        if (!q) return true;
        return (
          plugin.label.toLowerCase().includes(q) ||
          plugin.description.toLowerCase().includes(q) ||
          plugin.category.toLowerCase().includes(q)
        );
      }),
    [layerQuery]
  );

  const handleAddLayer = (type: LayerType) => {
    const plugin = LAYER_REGISTRY[type];
    const id = `layer_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 5)}`;
    const insertIdx = Math.max(1, draft.nodes.length - 1);
    const prevNode = draft.nodes[insertIdx - 1];
    const newNode: LayerNode = {
      id,
      name: `${plugin.shortLabel} ${draft.nodes.length}`,
      type,
      params: { ...plugin.defaultParams },
      position: { x: (prevNode?.position.x ?? 80) + 210, y: prevNode?.position.y ?? 160 },
    };
    const nextNodes = [
      ...draft.nodes.slice(0, insertIdx),
      newNode,
      ...draft.nodes.slice(insertIdx),
    ].map((n, i) => ({
      ...n,
      position: { x: 60 + i * 215, y: 150 },
    }));
    setDraft({
      ...draft,
      nodes: nextNodes,
      edges: buildSequentialEdges(nextNodes),
      updatedAt: new Date().toISOString(),
    });
    setSelectedId(id);
  };

  const handleDuplicate = (node: LayerNode) => {
    if (node.type === 'input' || node.type === 'output') return;
    const idx = draft.nodes.findIndex((n) => n.id === node.id);
    if (idx < 0) return;
    const id = `layer_${Date.now().toString(36)}`;
    const copy: LayerNode = {
      ...node,
      id,
      name: `${node.name} Copy`,
      params: { ...node.params },
      position: { x: node.position.x + 215, y: node.position.y },
    };
    const nextNodes = [...draft.nodes.slice(0, idx + 1), copy, ...draft.nodes.slice(idx + 1)].map(
      (n, i) => ({ ...n, position: { x: 60 + i * 215, y: n.position.y } })
    );
    setDraft({
      ...draft,
      nodes: nextNodes,
      edges: buildSequentialEdges(nextNodes),
      updatedAt: new Date().toISOString(),
    });
    setSelectedId(id);
  };

  const handleDelete = (nodeId: string) => {
    const node = draft.nodes.find((n) => n.id === nodeId);
    if (!node || node.type === 'input' || node.type === 'output') return;
    const nextNodes = draft.nodes.filter((n) => n.id !== nodeId);
    setDraft({
      ...draft,
      nodes: nextNodes,
      edges: buildSequentialEdges(nextNodes),
      updatedAt: new Date().toISOString(),
    });
    setSelectedId(nextNodes[0]?.id ?? '');
  };

  const handleMoveOrder = (nodeId: string, dir: -1 | 1) => {
    const idx = draft.nodes.findIndex((n) => n.id === nodeId);
    const target = idx + dir;
    if (idx <= 0 || idx >= draft.nodes.length - 1 || target <= 0 || target >= draft.nodes.length - 1) {
      return;
    }
    const next = draft.nodes.slice();
    const [item] = next.splice(idx, 1);
    next.splice(target, 0, item);
    const positioned = next.map((n, i) => ({ ...n, position: { x: 60 + i * 215, y: n.position.y } }));
    setDraft({ ...draft, nodes: positioned, edges: buildSequentialEdges(positioned) });
  };

  const handleParamChange = (nodeId: string, key: keyof LayerNode['params'], val: unknown) => {
    setDraft({
      ...draft,
      nodes: draft.nodes.map((n) =>
        n.id === nodeId ? { ...n, params: { ...n.params, [key]: val } } : n
      ),
      updatedAt: new Date().toISOString(),
    });
  };

  const handleConnectClick = (nodeId: string) => {
    if (!connectSourceId) {
      setConnectSourceId(nodeId);
      return;
    }
    if (connectSourceId === nodeId) {
      setConnectSourceId(null);
      return;
    }
    const exists = draft.edges.some((e) => e.source === connectSourceId && e.target === nodeId);
    if (!exists) {
      setDraft({
        ...draft,
        edges: [
          ...draft.edges,
          { id: `edge_${connectSourceId}_${nodeId}`, source: connectSourceId, target: nodeId },
        ],
      });
    }
    setConnectSourceId(null);
  };

  const handleApplyClick = () => {
    const impact = analyzeArchitectureChange(graph, inferredDraft);
    if (impact.severity === 'safe_hot_swap') {
      onApplyGraph(inferredDraft, true);
      return;
    }
    setPendingImpact({ impact, nextGraph: inferredDraft });
  };

  const nodeMap = new Map(inferredDraft.nodes.map((n) => [n.id, n]));
  const canvasWidth = Math.max(760, inferredDraft.nodes.length * 195 + 80);

  return (
    <div className="flex flex-1 min-h-0 min-w-0 w-full overflow-hidden flex-col lg:flex-row">
      {/* Left searchable layer library */}
      <aside className="lg:w-[232px] shrink-0 border-b lg:border-b-0 lg:border-r border-[var(--border-hairline)] bg-[var(--bg-surface)] flex flex-col">
        <div className="p-3 border-b border-[var(--border-hairline)] space-y-2">
          <h2 className="text-[13px] font-semibold text-[var(--text-primary)]">Layer Library</h2>
          <div className="relative">
            <Search className="absolute left-2.5 top-2 h-3.5 w-3.5 text-[var(--text-muted)]" />
            <input
              type="text"
              value={layerQuery}
              onChange={(e) => setLayerQuery(e.target.value)}
              placeholder="Filter layers..."
              className="w-full h-7.5 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-canvas)] pl-8 pr-2 text-xs outline-none focus:border-[var(--accent)]"
            />
          </div>
        </div>

        <div className="flex-1 overflow-y-auto p-2.5 space-y-1.5">
          {filteredLayerTypes.map((type) => {
            const plugin = LAYER_REGISTRY[type];
            return (
              <button
                key={type}
                type="button"
                onClick={() => handleAddLayer(type)}
                className="interactive-card w-full rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-2.5 text-left cursor-pointer group"
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="text-xs font-medium text-[var(--text-primary)]">
                    {plugin.label}
                  </span>
                  <Plus className="h-3.5 w-3.5 text-[var(--text-muted)] group-hover:text-[var(--accent)]" />
                </div>
                <p className="mt-1 text-[11px] text-[var(--text-muted)] leading-snug">
                  {plugin.description}
                </p>
              </button>
            );
          })}
        </div>
      </aside>

      {/* Center drag-and-drop DAG canvas */}
      <main className="flex-1 min-w-0 overflow-hidden flex flex-col bg-[var(--bg-canvas)]">
        <div
          data-tour="arch-toolbar"
          className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--border-hairline)] bg-[var(--bg-surface)] px-4 py-2.5"
        >
          <div className="flex items-center gap-3">
            <h1 className="text-sm font-semibold text-[var(--text-primary)]">
              Architecture Graph
            </h1>
            <span className="text-xs text-[var(--text-muted)]">
              {summary.isValid ? (
                <span className="inline-flex items-center gap-1 text-emerald-600 dark:text-emerald-400">
                  <CheckCircle2 className="h-3.5 w-3.5" /> Valid · {summary.totalParams.toLocaleString()} params
                </span>
              ) : (
                <span className="inline-flex items-center gap-1 text-red-600 dark:text-red-400">
                  <AlertTriangle className="h-3.5 w-3.5" /> {summary.issues.filter((i) => i.severity === 'error').length} error(s)
                </span>
              )}
            </span>
          </div>

          <div className="flex items-center gap-2">
            <Button
              variant="secondary"
              size="sm"
              disabled={exportingPng}
              aria-label="Export architecture graph as PNG"
              onClick={async () => {
                try {
                  setExportingPng(true);
                  const dims = await downloadDiagramPng({
                    graph: inferredDraft,
                    theme,
                    mode: 'architecture',
                    scale: 3,
                  });
                  toast.success(`Exported architecture PNG (${dims.width}×${dims.height}px)`);
                } catch (err) {
                  toast.error(err instanceof Error ? err.message : 'PNG export failed');
                } finally {
                  setExportingPng(false);
                }
              }}
            >
              {exportingPng ? <LoadingSpinner size="xs" /> : <Download className="h-3.5 w-3.5" />}
              Export PNG
            </Button>
            <Button
              variant="secondary"
              size="sm"
              onClick={() => {
                setDraft({
                  ...draft,
                  edges: buildSequentialEdges(draft.nodes),
                });
                setConnectSourceId(null);
              }}
            >
              Auto-Connect
            </Button>
            {hasUnsavedChanges && (
              <Button
                variant="tertiary"
                size="sm"
                onClick={() => setDraft(JSON.parse(JSON.stringify(graph)))}
              >
                Discard
              </Button>
            )}
            <Button
              variant="primary"
              size="sm"
              disabled={!summary.isValid || !hasUnsavedChanges}
              onClick={handleApplyClick}
            >
              Apply Architecture
            </Button>
          </div>
        </div>

        {/* Graph Canvas */}
        <div
          className="relative flex-1 overflow-auto p-6"
          onPointerMove={(e) => {
            if (!dragRef.current) return;
            const rect = e.currentTarget.getBoundingClientRect();
            const nx = Math.max(20, e.clientX - rect.left + e.currentTarget.scrollLeft - dragRef.current.offsetX);
            const ny = Math.max(20, e.clientY - rect.top + e.currentTarget.scrollTop - dragRef.current.offsetY);
            const id = dragRef.current.nodeId;
            setDraft((prev) => ({
              ...prev,
              nodes: prev.nodes.map((n) => (n.id === id ? { ...n, position: { x: nx, y: ny } } : n)),
            }));
          }}
          onPointerUp={() => {
            dragRef.current = null;
          }}
        >
          <div className="relative min-h-[380px]" style={{ width: `${canvasWidth}px` }}>
            {/* SVG bezier edges */}
            <svg
              className="pointer-events-none absolute inset-0 h-full w-full"
              style={{ width: `${canvasWidth}px`, height: '420px' }}
            >
              {inferredDraft.edges.map((edge) => {
                const src = nodeMap.get(edge.source);
                const dst = nodeMap.get(edge.target);
                if (!src || !dst) return null;
                const x1 = src.position.x + 178;
                const y1 = src.position.y + 46;
                const x2 = dst.position.x;
                const y2 = dst.position.y + 46;
                const mx = (x1 + x2) / 2;
                return (
                  <g key={edge.id} className="pointer-events-auto">
                    <path
                      d={`M ${x1} ${y1} C ${mx} ${y1}, ${mx} ${y2}, ${x2} ${y2}`}
                      fill="none"
                      stroke="var(--border-strong)"
                      strokeWidth={2}
                      className="cursor-pointer hover:stroke-red-500 transition-colors"
                      onClick={() =>
                        setDraft((prev) => ({
                          ...prev,
                          edges: prev.edges.filter((e) => e.id !== edge.id),
                        }))
                      }
                    >
                      <title>Click to remove edge</title>
                    </path>
                  </g>
                );
              })}
            </svg>

            {/* Layer Nodes */}
            {inferredDraft.nodes.map((node) => {
              const plugin = LAYER_REGISTRY[node.type];
              const isSelected = node.id === selectedId;
              const isConnectSrc = connectSourceId === node.id;
              return (
                <div
                  key={node.id}
                  style={{ left: node.position.x, top: node.position.y }}
                  onPointerDown={(e) => {
                    if ((e.target as HTMLElement).closest('button')) return;
                    const rect = e.currentTarget.getBoundingClientRect();
                    dragRef.current = {
                      nodeId: node.id,
                      offsetX: e.clientX - rect.left,
                      offsetY: e.clientY - rect.top,
                    };
                    setSelectedId(node.id);
                  }}
                  onClick={() => setSelectedId(node.id)}
                  className={`absolute w-[178px] select-none rounded-xl border bg-[var(--bg-surface)] p-3 shadow-xs transition-all duration-200 ease-[cubic-bezier(0.22,1,0.36,1)] hover:shadow-md hover:-translate-y-[1px] cursor-grab active:cursor-grabbing ${
                    node.error
                      ? 'border-red-500'
                      : isConnectSrc
                        ? 'border-amber-500 ring-2 ring-amber-500/20'
                        : isSelected
                          ? 'border-[var(--accent)] ring-2 ring-[var(--accent)]/15'
                          : 'border-[var(--border-hairline)] hover:border-[var(--border-strong)]'
                  }`}
                >
                  <div className="flex items-start justify-between gap-1">
                    <div className="min-w-0">
                      <div className="text-[11px] font-mono text-[var(--text-muted)]">
                        {plugin.shortLabel}
                      </div>
                      <div className="text-[13px] font-semibold text-[var(--text-primary)] truncate">
                        {node.name}
                      </div>
                    </div>
                    <button
                      type="button"
                      title={connectSourceId ? 'Connect to this layer' : 'Start connection'}
                      aria-label={`Connect ${node.name}`}
                      onClick={(e) => {
                        e.stopPropagation();
                        handleConnectClick(node.id);
                      }}
                      className={`p-1 rounded hover:bg-[var(--bg-subtle)] cursor-pointer ${
                        isConnectSrc ? 'text-amber-500' : 'text-[var(--text-muted)]'
                      }`}
                    >
                      {connectSourceId && !isConnectSrc ? (
                        <ArrowRight className="h-3.5 w-3.5" />
                      ) : (
                        <Link2 className="h-3.5 w-3.5" />
                      )}
                    </button>
                  </div>

                  <div className="mt-2.5 flex items-center justify-between font-mono text-[10.5px] tabular-nums text-[var(--text-secondary)]">
                    <span>{formatShape(node.inputShape)} → {formatShape(node.outputShape)}</span>
                  </div>

                  <div className="mt-1.5 flex items-center justify-between text-[11px] text-[var(--text-muted)]">
                    <span>{node.params.activation ?? node.type}</span>
                    <span className="font-mono tabular-nums">{(node.paramCount ?? 0).toLocaleString()} p</span>
                  </div>

                  {node.error && (
                    <div className="mt-2 text-[10.5px] text-red-600 dark:text-red-400 leading-tight">
                      {node.error}
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </div>

        {/* Validation & Complexity Strip */}
        <div className="border-t border-[var(--border-hairline)] bg-[var(--bg-surface)] px-4 py-3 flex flex-wrap items-center justify-between gap-4 text-xs">
          <div className="flex flex-wrap items-center gap-5 font-mono tabular-nums">
            <span>
              <span className="font-sans text-[var(--text-muted)]">Trainable </span>
              {summary.trainableParams.toLocaleString()}
            </span>
            <span>
              <span className="font-sans text-[var(--text-muted)]">Non-trainable </span>
              {summary.nonTrainableParams.toLocaleString()}
            </span>
            <span>
              <span className="font-sans text-[var(--text-muted)]">FLOPs </span>
              {summary.totalFlops.toLocaleString()}
            </span>
            <span>
              <span className="font-sans text-[var(--text-muted)]">Est. Memory </span>
              {(summary.estimatedMemoryBytes / 1024).toFixed(1)} KB
            </span>
          </div>

          {summary.issues.length > 0 && (
            <div className="text-[11px] text-amber-600 dark:text-amber-400 truncate max-w-md">
              {summary.issues[0].message}
            </div>
          )}
        </div>
      </main>

      {/* Right Layer Config Inspector */}
      <aside className="lg:w-[278px] shrink-0 border-t lg:border-t-0 lg:border-l border-[var(--border-hairline)] bg-[var(--bg-surface)] overflow-y-auto p-4 space-y-4">
        {selectedNode ? (
          <>
            <div className="flex items-start justify-between gap-2">
              <div>
                <div className="text-[11px] text-[var(--text-muted)]">
                  {LAYER_REGISTRY[selectedNode.type].label}
                </div>
                <input
                  type="text"
                  value={selectedNode.name}
                  aria-label="Layer name"
                  onChange={(e) =>
                    setDraft((prev) => ({
                      ...prev,
                      nodes: prev.nodes.map((n) =>
                        n.id === selectedNode.id ? { ...n, name: e.target.value } : n
                      ),
                    }))
                  }
                  className="mt-0.5 w-full bg-transparent text-sm font-semibold text-[var(--text-primary)] outline-none border-b border-transparent focus:border-[var(--accent)]"
                />
              </div>
              {selectedNode.type !== 'input' && selectedNode.type !== 'output' && (
                <div className="flex items-center gap-0.5">
                  <Button
                    variant="icon"
                    size="icon"
                    className="h-7 w-7"
                    title="Duplicate layer"
                    aria-label="Duplicate layer"
                    onClick={() => handleDuplicate(selectedNode)}
                  >
                    <Copy className="h-3.5 w-3.5" />
                  </Button>
                  <Button
                    variant="icon"
                    size="icon"
                    className="h-7 w-7 text-red-600"
                    title="Delete layer"
                    aria-label="Delete layer"
                    onClick={() => handleDelete(selectedNode.id)}
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </Button>
                </div>
              )}
            </div>

            <div className="rounded-lg bg-[var(--bg-subtle)] p-2.5 font-mono text-[11px] text-[var(--text-secondary)]">
              {LAYER_REGISTRY[selectedNode.type].mathFormula}
            </div>

            {selectedNode.type !== 'input' && selectedNode.type !== 'output' && (
              <div className="flex gap-1.5">
                <Button
                  variant="secondary"
                  size="sm"
                  className="flex-1"
                  onClick={() => handleMoveOrder(selectedNode.id, -1)}
                >
                  Move Earlier
                </Button>
                <Button
                  variant="secondary"
                  size="sm"
                  className="flex-1"
                  onClick={() => handleMoveOrder(selectedNode.id, 1)}
                >
                  Move Later
                </Button>
              </div>
            )}

            <div className="space-y-3 pt-1">
              {LAYER_REGISTRY[selectedNode.type].configSchema.map((field) => {
                const value = selectedNode.params[field.key];
                if (field.type === 'boolean') {
                  return (
                    <SwitchField
                      key={field.key}
                      label={field.label}
                      checked={value !== false}
                      onChange={(checked) => handleParamChange(selectedNode.id, field.key, checked)}
                      description={field.description}
                    />
                  );
                }
                if (field.type === 'select') {
                  return (
                    <label key={field.key} className="block space-y-1">
                      <span className="text-xs text-[var(--text-secondary)]">{field.label}</span>
                      <select
                        value={String(value ?? field.options?.[0]?.value ?? '')}
                        onChange={(e) => handleParamChange(selectedNode.id, field.key, e.target.value)}
                        className="w-full h-8 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 text-xs"
                      >
                        {field.options?.map((o) => (
                          <option key={o.value} value={o.value}>
                            {o.label}
                          </option>
                        ))}
                      </select>
                    </label>
                  );
                }
                return (
                  <label key={field.key} className="block space-y-1">
                    <span className="flex justify-between text-xs text-[var(--text-secondary)]">
                      <span>{field.label}</span>
                      <span className="font-mono tabular-nums text-[var(--text-primary)]">
                        {String(value ?? 0)}
                      </span>
                    </span>
                    <input
                      type="number"
                      min={field.min}
                      max={field.max}
                      step={field.step ?? 1}
                      value={Number(value ?? 0)}
                      onChange={(e) =>
                        handleParamChange(selectedNode.id, field.key, Number(e.target.value))
                      }
                      className="w-full h-8 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 font-mono text-xs tabular-nums outline-none focus:border-[var(--accent)]"
                    />
                  </label>
                );
              })}
            </div>

            <div className="border-t border-[var(--border-hairline)] pt-3 space-y-1.5 text-xs">
              <div className="flex justify-between">
                <span className="text-[var(--text-muted)]">Input Tensor</span>
                <span className="font-mono tabular-nums">{formatShape(selectedNode.inputShape)}</span>
              </div>
              <div className="flex justify-between">
                <span className="text-[var(--text-muted)]">Output Tensor</span>
                <span className="font-mono tabular-nums">{formatShape(selectedNode.outputShape)}</span>
              </div>
              <div className="flex justify-between">
                <span className="text-[var(--text-muted)]">Parameters</span>
                <span className="font-mono tabular-nums">{(selectedNode.paramCount ?? 0).toLocaleString()}</span>
              </div>
            </div>

            {draft.edges.some((e) => e.source === selectedNode.id || e.target === selectedNode.id) && (
              <div className="border-t border-[var(--border-hairline)] pt-3 space-y-1.5">
                <div className="text-[11px] text-[var(--text-muted)]">Connections</div>
                {draft.edges
                  .filter((e) => e.source === selectedNode.id || e.target === selectedNode.id)
                  .map((e) => (
                    <div
                      key={e.id}
                      className="flex items-center justify-between text-[11px] rounded-md bg-[var(--bg-subtle)] px-2 py-1"
                    >
                      <span className="truncate">
                        {nodeMap.get(e.source)?.name} → {nodeMap.get(e.target)?.name}
                      </span>
                      <button
                        type="button"
                        aria-label="Disconnect edge"
                        onClick={() =>
                          setDraft((prev) => ({
                            ...prev,
                            edges: prev.edges.filter((edge) => edge.id !== e.id),
                          }))
                        }
                        className="text-[var(--text-muted)] hover:text-red-500 cursor-pointer"
                      >
                        <Unlink className="h-3 w-3" />
                      </button>
                    </div>
                  ))}
              </div>
            )}
          </>
        ) : (
          <div className="text-xs text-[var(--text-muted)]">Select a layer node to configure it.</div>
        )}
      </aside>

      {/* Hot-Swap Impact Confirmation Dialog */}
      <Dialog.Root open={pendingImpact !== null} onOpenChange={(o) => !o && setPendingImpact(null)}>
        <Dialog.Portal>
          <Dialog.Overlay className="fixed inset-0 z-50 bg-black/35 backdrop-blur-xs" />
          <Dialog.Content className="fixed left-1/2 top-1/2 z-50 w-[min(480px,92vw)] -translate-x-1/2 -translate-y-1/2 rounded-xl border border-[var(--border-strong)] bg-[var(--bg-surface)] p-5 shadow-2xl space-y-4">
            <Dialog.Title className="text-base font-semibold text-[var(--text-primary)]">
              Architecture Change Impact
            </Dialog.Title>
            <Dialog.Description className="text-xs leading-relaxed text-[var(--text-secondary)]">
              {pendingImpact?.impact.recommendation}
            </Dialog.Description>
            {pendingImpact && (
              <div className="rounded-lg bg-[var(--bg-subtle)] p-3 space-y-1.5 text-xs">
                <div className="font-medium text-[var(--text-primary)]">
                  Preserved layers: {pendingImpact.impact.preservedLayerIds.length} · Reinitialized:{' '}
                  {pendingImpact.impact.reinitializedLayerIds.length} · Removed:{' '}
                  {pendingImpact.impact.removedLayerIds.length}
                </div>
                <ul className="list-disc pl-4 space-y-0.5 text-[var(--text-secondary)]">
                  {pendingImpact.impact.reasons.slice(0, 5).map((r, i) => (
                    <li key={i}>{r}</li>
                  ))}
                </ul>
              </div>
            )}
            <div className="flex flex-wrap justify-end gap-2 pt-1">
              <Button variant="tertiary" size="sm" onClick={() => setPendingImpact(null)}>
                Cancel
              </Button>
              <Button
                variant="secondary"
                size="sm"
                onClick={() => {
                  if (pendingImpact) onApplyGraph(pendingImpact.nextGraph, false);
                  setPendingImpact(null);
                }}
              >
                Reinitialize All
              </Button>
              {pendingImpact?.impact.canPreserveWeights && (
                <Button
                  variant="primary"
                  size="sm"
                  onClick={() => {
                    if (pendingImpact) onApplyGraph(pendingImpact.nextGraph, true);
                    setPendingImpact(null);
                  }}
                >
                  Preserve Compatible Weights
                </Button>
              )}
            </div>
          </Dialog.Content>
        </Dialog.Portal>
      </Dialog.Root>
    </div>
  );
}
