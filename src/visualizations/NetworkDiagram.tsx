import React, { useMemo } from 'react';
import type {
  ComputationalGraph,
  LayerInspectionData,
  SelectionTarget,
} from '../domain/types';
import { formatShape } from '../engine/tensor';

interface NetworkDiagramProps {
  graph: ComputationalGraph;
  layers: LayerInspectionData[];
  selection: SelectionTarget;
  onSelect: (target: SelectionTarget) => void;
  theme: 'light' | 'dark';
  className?: string;
}

const MAX_VISIBLE_NEURONS = 10;

export function NetworkDiagram({
  graph,
  layers,
  selection,
  onSelect,
  theme,
  className = '',
}: NetworkDiagramProps) {
  const layout = useMemo(() => {
    const viewW = 580;
    const viewH = 264;
    const padX = 48;
    const padY = 46;
    const cols = layers.filter(
      (l) => l.type === 'input' || l.type === 'dense' || l.type === 'output' || l.type === 'conv2d' || l.type === 'maxpool2d' || l.type === 'avgpool2d' || l.type === 'flatten'
    );
    const activeCols = cols.length > 0 ? cols : layers;
    const colGap = activeCols.length > 1 ? (viewW - padX * 2) / (activeCols.length - 1) : 0;

    const columnPositions = activeCols.map((layer, cIdx) => {
      const cx = activeCols.length === 1 ? viewW / 2 : padX + cIdx * colGap;
      const isSpatial = layer.outputShape.length === 3;
      const count = isSpatial
        ? Math.min(MAX_VISIBLE_NEURONS, layer.outputShape[2])
        : Math.min(MAX_VISIBLE_NEURONS, Math.max(1, layer.outputShape[0] ?? 1));
      const totalAvail = layer.outputShape.length === 3 ? layer.outputShape[2] : layer.outputShape[0] ?? 1;
      const truncated = totalAvail > count;

      const usableH = viewH - padY * 2;
      const gap = count > 1 ? Math.min(30, usableH / (count - 1)) : 0;
      const startY = viewH / 2 + 8 - ((count - 1) * gap) / 2;

      const nodes = Array.from({ length: count }, (_, i) => ({
        index: i,
        x: cx,
        y: startY + i * gap,
        activation: layer.lastActivations?.[i] ?? 0,
        bias: layer.biases?.[i],
      }));

      return { layer, cx, nodes, truncated, totalAvail };
    });

    const nodeMeta = new Map(graph.nodes.map((n) => [n.id, n]));
    return { viewW, viewH, columnPositions, nodeMeta };
  }, [graph.nodes, layers]);

  const posColor = theme === 'dark' ? '#60A5FA' : '#2563EB';
  const negColor = theme === 'dark' ? '#F59E0B' : '#D97706';

  return (
    <div className={`panel-surface w-full overflow-hidden rounded-xl px-2 py-2 ${className}`}>
      <svg
        viewBox={`0 0 ${layout.viewW} ${layout.viewH}`}
        className="w-full h-auto block select-none"
        role="img"
        aria-label="Interactive neural network topology diagram"
      >
        {/* Weighted connections between adjacent dense-like columns */}
        <g>
          {layout.columnPositions.slice(0, -1).map((srcCol, idx) => {
            const dstCol = layout.columnPositions[idx + 1];
            const W = dstCol.layer.weights;
            const isDenseEdge = (dstCol.layer.type === 'dense' || dstCol.layer.type === 'output') && W;

            return srcCol.nodes.map((sNode) =>
              dstCol.nodes.map((dNode) => {
                const w = isDenseEdge ? W?.[dNode.index]?.[sNode.index] ?? 0 : 0.25;
                const mag = Math.min(1, Math.abs(w) / 2.2);
                const isSelected =
                  selection.kind === 'connection' &&
                  selection.sourceLayerId === srcCol.layer.id &&
                  selection.targetLayerId === dstCol.layer.id &&
                  selection.sourceNeuronIndex === sNode.index &&
                  selection.targetNeuronIndex === dNode.index;

                const stroke = !isDenseEdge
                  ? theme === 'dark' ? 'rgba(148,163,184,0.22)' : 'rgba(100,116,139,0.22)'
                  : w >= 0
                    ? posColor
                    : negColor;

                const strokeOpacity = isSelected ? 1 : isDenseEdge ? 0.14 + mag * 0.72 : 0.45;
                const strokeWidth = isSelected ? 3.2 : isDenseEdge ? 0.7 + mag * 2.4 : 1;

                return (
                  <line
                    key={`${srcCol.layer.id}-${sNode.index}-${dstCol.layer.id}-${dNode.index}`}
                    x1={sNode.x}
                    y1={sNode.y}
                    x2={dNode.x}
                    y2={dNode.y}
                    stroke={stroke}
                    strokeOpacity={strokeOpacity}
                    strokeWidth={strokeWidth}
                    strokeLinecap="round"
                    className={isDenseEdge ? 'cursor-pointer transition-all duration-150 hover:stroke-opacity-100' : 'transition-opacity duration-150'}
                    onClick={() => {
                      if (!isDenseEdge) return;
                      onSelect({
                        kind: 'connection',
                        sourceLayerId: srcCol.layer.id,
                        sourceNeuronIndex: sNode.index,
                        targetLayerId: dstCol.layer.id,
                        targetNeuronIndex: dNode.index,
                      });
                    }}
                  />
                );
              })
            );
          })}
        </g>

        {/* Layer labels & neurons */}
        {layout.columnPositions.map((col) => {
          const graphNode = layout.nodeMeta.get(col.layer.id);
          const actLabel = graphNode?.params.activation ? graphNode.params.activation : '';
          const isLayerSelected = selection.kind === 'layer' && selection.layerId === col.layer.id;

          return (
            <g key={col.layer.id}>
              <g
                className="cursor-pointer"
                onClick={() => onSelect({ kind: 'layer', layerId: col.layer.id })}
              >
                <text
                  x={col.cx}
                  y={18}
                  textAnchor="middle"
                  className="text-[11px] font-medium"
                  fill={isLayerSelected ? posColor : theme === 'dark' ? '#E2E8F0' : '#0F172A'}
                >
                  {col.layer.name}
                </text>
                <text
                  x={col.cx}
                  y={31}
                  textAnchor="middle"
                  className="text-[9.5px] font-mono"
                  fill={theme === 'dark' ? '#94A3B8' : '#64748B'}
                >
                  {formatShape(col.layer.outputShape)}
                  {actLabel ? ` · ${actLabel}` : ''}
                </text>
              </g>

              {col.nodes.map((node) => {
                const isSelected =
                  selection.kind === 'neuron' &&
                  selection.layerId === col.layer.id &&
                  selection.neuronIndex === node.index;
                const a = Math.max(-1, Math.min(1, node.activation));
                const intensity = Math.min(0.82, Math.abs(a) * 0.72);
                const fillRgb =
                  a >= 0
                    ? theme === 'dark'
                      ? `rgba(96, 165, 250, ${0.14 + intensity})`
                      : `rgba(37, 99, 235, ${0.08 + intensity * 0.8})`
                    : theme === 'dark'
                      ? `rgba(245, 158, 11, ${0.14 + intensity})`
                      : `rgba(217, 119, 6, ${0.08 + intensity * 0.8})`;
                const strokeCol = isSelected
                  ? theme === 'dark' ? '#FFFFFF' : '#0F172A'
                  : theme === 'dark' ? 'rgba(226,232,240,0.28)' : 'rgba(15,23,42,0.18)';

                return (
                  <g
                    key={`${col.layer.id}-n-${node.index}`}
                    className="cursor-pointer transition-transform duration-150 hover:scale-[1.12]"
                    style={{ transformOrigin: `${node.x}px ${node.y}px` }}
                    onClick={() =>
                      onSelect({ kind: 'neuron', layerId: col.layer.id, neuronIndex: node.index })
                    }
                  >
                    {col.layer.outputShape.length === 3 ? (
                      <rect
                        x={node.x - 10}
                        y={node.y - 10}
                        width={20}
                        height={20}
                        rx={4}
                        fill={fillRgb}
                        stroke={strokeCol}
                        strokeWidth={isSelected ? 2.2 : 1.1}
                      />
                    ) : (
                      <circle
                        cx={node.x}
                        cy={node.y}
                        r={10.5}
                        fill={fillRgb}
                        stroke={strokeCol}
                        strokeWidth={isSelected ? 2.2 : 1.1}
                      />
                    )}
                    <text
                      x={node.x}
                      y={node.y + 3}
                      textAnchor="middle"
                      className="text-[7.5px] font-mono pointer-events-none"
                      fill={
                        intensity > 0.55
                          ? '#FFFFFF'
                          : theme === 'dark' ? '#E2E8F0' : '#0F172A'
                      }
                    >
                      {a.toFixed(1)}
                    </text>
                  </g>
                );
              })}

              {col.truncated && (
                <text
                  x={col.cx}
                  y={layout.viewH - 12}
                  textAnchor="middle"
                  className="text-[9.5px] font-mono"
                  fill={theme === 'dark' ? '#94A3B8' : '#64748B'}
                >
                  +{col.totalAvail - col.nodes.length} more
                </text>
              )}
            </g>
          );
        })}
      </svg>
    </div>
  );
}
