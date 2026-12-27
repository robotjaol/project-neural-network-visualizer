import React from 'react';
import type { ConfusionMatrixResult } from '../domain/types';

function divergingColor(val: number, maxAbs: number, theme: 'light' | 'dark'): string {
  const norm = Math.max(-1, Math.min(1, val / Math.max(1e-6, maxAbs)));
  if (norm >= 0) {
    const a = 0.08 + norm * 0.78;
    return theme === 'dark' ? `rgba(96, 165, 250, ${a})` : `rgba(37, 99, 235, ${a})`;
  }
  const a = 0.08 + Math.abs(norm) * 0.78;
  return theme === 'dark' ? `rgba(245, 158, 11, ${a})` : `rgba(217, 119, 6, ${a})`;
}

export function WeightHeatmap({
  matrix,
  title,
  subtitle,
  theme,
}: {
  matrix: number[][];
  title: string;
  subtitle?: string;
  theme: 'light' | 'dark';
}) {
  const maxAbs = Math.max(
    0.05,
    ...matrix.flatMap((r) => r.map((v) => Math.abs(v)))
  );
  const rows = matrix.length;
  const cols = matrix[0]?.length ?? 0;

  return (
    <div className="panel-surface rounded-xl p-3.5 space-y-2.5">
      <div className="flex items-baseline justify-between gap-2">
        <span className="text-[13px] font-medium text-[var(--text-primary)]">{title}</span>
        <span className="font-mono text-[11px] tabular-nums text-[var(--text-muted)]">
          {subtitle ?? `[${rows}×${cols}] max |w|=${maxAbs.toFixed(2)}`}
        </span>
      </div>
      <div className="overflow-x-auto">
        <div
          className="inline-grid gap-[2px]"
          style={{ gridTemplateColumns: `repeat(${cols}, minmax(22px, 1fr))` }}
        >
          {matrix.map((row, r) =>
            row.map((val, c) => (
              <div
                key={`${r}-${c}`}
                title={`[${r}, ${c}] = ${val.toFixed(4)}`}
                className="flex h-6 items-center justify-center rounded-[3px] font-mono text-[9.5px] tabular-nums transition-all duration-150 hover:scale-110 hover:z-10 hover:shadow-xs"
                style={{
                  backgroundColor: divergingColor(val, maxAbs, theme),
                  color:
                    Math.abs(val) / maxAbs > 0.55
                      ? '#FFFFFF'
                      : theme === 'dark' ? '#E2E8F0' : '#0F172A',
                }}
              >
                {cols <= 10 ? val.toFixed(1) : ''}
              </div>
            ))
          )}
        </div>
      </div>
    </div>
  );
}

export function HistogramChart({
  values,
  title,
  color = 'var(--accent)',
  bins = 16,
}: {
  values: number[];
  title: string;
  color?: string;
  bins?: number;
}) {
  if (values.length === 0) {
    return (
      <div className="panel-surface rounded-xl p-3.5 text-xs text-[var(--text-muted)]">
        {title}: No values recorded yet.
      </div>
    );
  }
  const min = Math.min(...values);
  const max = Math.max(...values);
  const span = Math.max(1e-6, max - min);
  const counts = new Array(bins).fill(0);
  for (const v of values) {
    const idx = Math.min(bins - 1, Math.floor(((v - min) / span) * bins));
    counts[idx] += 1;
  }
  const maxCount = Math.max(1, ...counts);

  return (
    <div className="panel-surface rounded-xl p-3.5 space-y-2">
      <div className="flex items-baseline justify-between gap-2">
        <span className="text-[13px] font-medium text-[var(--text-primary)]">{title}</span>
        <span className="font-mono text-[11px] tabular-nums text-[var(--text-muted)]">
          [{min.toFixed(3)}, {max.toFixed(3)}]
        </span>
      </div>
      <div className="flex h-20 items-end gap-[2px] pt-2">
        {counts.map((c, i) => (
          <div
            key={i}
            title={`count: ${c}`}
            className="flex-1 rounded-t-[2px] transition-all"
            style={{
              height: `${Math.max(4, (c / maxCount) * 100)}%`,
              backgroundColor: color,
              opacity: 0.72,
            }}
          />
        ))}
      </div>
    </div>
  );
}

export function ConfusionMatrixView({
  confusion,
  theme,
}: {
  confusion: ConfusionMatrixResult;
  theme: 'light' | 'dark';
}) {
  const maxCell = Math.max(1, ...confusion.matrix.flat());

  return (
    <div className="space-y-4">
      <div className="overflow-x-auto">
        <table className="w-full max-w-md border-separate border-spacing-1 text-center text-xs">
          <thead>
            <tr>
              <th className="p-1 text-[11px] font-normal text-[var(--text-muted)] text-left">
                Actual \ Pred
              </th>
              {confusion.labels.map((lbl) => (
                <th key={lbl} className="p-1 font-medium text-[var(--text-secondary)]">
                  {lbl}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {confusion.matrix.map((row, r) => (
              <tr key={r}>
                <td className="p-1 text-left font-medium text-[var(--text-secondary)] whitespace-nowrap">
                  {confusion.labels[r]}
                </td>
                {row.map((val, c) => {
                  const ratio = val / maxCell;
                  const isDiag = r === c;
                  const bg = isDiag
                    ? theme === 'dark'
                      ? `rgba(59, 130, 246, ${0.18 + ratio * 0.65})`
                      : `rgba(37, 99, 235, ${0.1 + ratio * 0.72})`
                    : theme === 'dark'
                      ? `rgba(245, 158, 11, ${val > 0 ? 0.14 + ratio * 0.52 : 0.04})`
                      : `rgba(217, 119, 6, ${val > 0 ? 0.1 + ratio * 0.52 : 0.04})`;
                  return (
                    <td
                      key={c}
                      className="rounded-md py-2.5 px-3 font-mono tabular-nums font-medium"
                      style={{
                        backgroundColor: bg,
                        color: ratio > 0.55 ? '#FFFFFF' : 'var(--text-primary)',
                      }}
                    >
                      {val}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="overflow-x-auto">
        <table className="w-full text-xs">
          <thead>
            <tr className="border-b border-[var(--border-hairline)] text-[var(--text-muted)]">
              <th className="py-1.5 text-left font-medium">Class</th>
              <th className="py-1.5 text-right font-medium">Precision</th>
              <th className="py-1.5 text-right font-medium">Recall</th>
              <th className="py-1.5 text-right font-medium">F1-Score</th>
              <th className="py-1.5 text-right font-medium">Support</th>
            </tr>
          </thead>
          <tbody className="font-mono tabular-nums">
            {confusion.perClass.map((row) => (
              <tr key={row.label} className="border-b border-[var(--border-hairline)]/60">
                <td className="py-1.5 font-sans text-[var(--text-primary)]">{row.label}</td>
                <td className="py-1.5 text-right">{(row.precision * 100).toFixed(1)}%</td>
                <td className="py-1.5 text-right">{(row.recall * 100).toFixed(1)}%</td>
                <td className="py-1.5 text-right">{(row.f1 * 100).toFixed(1)}%</td>
                <td className="py-1.5 text-right text-[var(--text-muted)]">{row.support}</td>
              </tr>
            ))}
            <tr className="font-semibold text-[var(--text-primary)]">
              <td className="py-2 font-sans">Macro Avg</td>
              <td className="py-2 text-right">{(confusion.macroPrecision * 100).toFixed(1)}%</td>
              <td className="py-2 text-right">{(confusion.macroRecall * 100).toFixed(1)}%</td>
              <td className="py-2 text-right">{(confusion.macroF1 * 100).toFixed(1)}%</td>
              <td className="py-2 text-right text-[var(--text-muted)]">
                {confusion.perClass.reduce((a, b) => a + b.support, 0)}
              </td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>
  );
}
