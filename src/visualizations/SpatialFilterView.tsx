import React from 'react';
import type { DatasetSplit, LayerInspectionData } from '../domain/types';

function PatchGrid({
  grid,
  size = 64,
  diverging = false,
}: {
  grid: number[][];
  size?: number;
  diverging?: boolean;
}) {
  const rows = grid.length;
  const cols = grid[0]?.length ?? 1;
  const flat = grid.flat();
  const maxAbs = Math.max(0.1, ...flat.map((v) => Math.abs(v)));

  return (
    <div
      className="grid gap-[1px] rounded-md overflow-hidden border border-[var(--border-hairline)] bg-[var(--border-hairline)]"
      style={{
        width: `${size}px`,
        height: `${size}px`,
        gridTemplateColumns: `repeat(${cols}, 1fr)`,
        gridTemplateRows: `repeat(${rows}, 1fr)`,
      }}
    >
      {flat.map((v, idx) => {
        let bg = '#ffffff';
        if (diverging) {
          const n = Math.max(-1, Math.min(1, v / maxAbs));
          bg =
            n >= 0
              ? `rgba(37, 99, 235, ${0.1 + n * 0.85})`
              : `rgba(217, 119, 6, ${0.1 + Math.abs(n) * 0.85})`;
        } else {
          const n = Math.max(0, Math.min(1, v / maxAbs));
          bg = `rgba(37, 99, 235, ${0.06 + n * 0.88})`;
        }
        return <div key={idx} style={{ backgroundColor: bg }} title={v.toFixed(3)} />;
      })}
    </div>
  );
}

export function SpatialFilterView({
  dataset,
  layers,
}: {
  dataset: DatasetSplit;
  layers: LayerInspectionData[];
}) {
  const samplePatches = dataset.all.slice(0, 6);
  const convLayers = layers.filter((l) => l.type === 'conv2d' || l.spatialActivations);
  const patchDim = dataset.stats.inputShape[0] ?? 6;

  return (
    <div className="space-y-4">
      <div className="rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-4 space-y-3">
        <div className="flex items-baseline justify-between">
          <h3 className="text-[13px] font-medium text-[var(--text-primary)]">
            2D Spatial Input Patches ({patchDim}×{patchDim})
          </h3>
          <span className="text-xs text-[var(--text-muted)]">
            Class 0: Stripes · Class 1: Cross
          </span>
        </div>
        <div className="flex flex-wrap gap-3">
          {samplePatches.map((pt, i) => {
            const grid: number[][] = [];
            for (let r = 0; r < patchDim; r++) {
              grid.push(Array.from(pt.features.subarray(r * patchDim, (r + 1) * patchDim)));
            }
            return (
              <div key={i} className="space-y-1 text-center">
                <PatchGrid grid={grid} size={64} />
                <div className="font-mono text-[10px] text-[var(--text-muted)]">
                  {pt.label === 1 ? 'Cross (1)' : 'Stripe (0)'}
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {convLayers.map((layer) => (
        <div
          key={layer.id}
          className="rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-4 space-y-3"
        >
          <div className="flex items-baseline justify-between">
            <h3 className="text-[13px] font-medium text-[var(--text-primary)]">
              {layer.name} — Learned Filters & Feature Maps
            </h3>
            <span className="font-mono text-[11px] text-[var(--text-muted)]">
              [{layer.outputShape.join('×')}]
            </span>
          </div>

          {layer.spatialFilters && (
            <div className="space-y-1.5">
              <div className="text-[11px] text-[var(--text-muted)]">Kernels (blue +, amber −)</div>
              <div className="flex flex-wrap gap-3">
                {layer.spatialFilters.map((f, fi) => (
                  <div key={fi} className="space-y-1 text-center">
                    <PatchGrid grid={f[0]} size={56} diverging />
                    <div className="font-mono text-[10px] text-[var(--text-muted)]">F{fi}</div>
                  </div>
                ))}
              </div>
            </div>
          )}

          {layer.spatialActivations && (
            <div className="space-y-1.5">
              <div className="text-[11px] text-[var(--text-muted)]">Activation maps (sample 0)</div>
              <div className="flex flex-wrap gap-3">
                {Array.from({ length: layer.outputShape[2] }, (_, ch) => {
                  const map = layer.spatialActivations!.map((row) => row.map((px) => px[ch]));
                  return (
                    <div key={ch} className="space-y-1 text-center">
                      <PatchGrid grid={map} size={60} />
                      <div className="font-mono text-[10px] text-[var(--text-muted)]">Ch {ch}</div>
                    </div>
                  );
                })}
              </div>
            </div>
          )}
        </div>
      ))}
    </div>
  );
}
