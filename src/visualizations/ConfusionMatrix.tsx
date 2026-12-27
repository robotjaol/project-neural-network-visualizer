import React, { useMemo, useState } from 'react';
import { motion } from 'framer-motion';
import { AlertCircle, CheckCircle2 } from 'lucide-react';
import type { ConfusionMatrixResult } from '../domain/types';
import { SegmentedControl } from '../components/ui/SegmentedControl';

type MatrixDisplayMode = 'counts' | 'row_pct' | 'all_pct';

interface ConfusionMatrixProps {
  confusion: ConfusionMatrixResult;
  theme: 'light' | 'dark';
}

export function ConfusionMatrix({ confusion, theme }: ConfusionMatrixProps) {
  const [mode, setMode] = useState<MatrixDisplayMode>('counts');
  const [selectedCell, setSelectedCell] = useState<{ r: number; c: number } | null>(null);
  const [hoveredCell, setHoveredCell] = useState<{ r: number; c: number } | null>(null);

  const stats = useMemo(() => {
    const n = confusion.matrix.length;
    const rowTotals = confusion.matrix.map((row) => row.reduce((a, b) => a + b, 0));
    const colTotals = Array.from({ length: n }, (_, c) =>
      confusion.matrix.reduce((sum, row) => sum + (row[c] ?? 0), 0)
    );
    const totalSamples = rowTotals.reduce((a, b) => a + b, 0);
    const correctCount = confusion.matrix.reduce((sum, row, i) => sum + (row[i] ?? 0), 0);
    const errorCount = Math.max(0, totalSamples - correctCount);
    const maxCell = Math.max(1, ...confusion.matrix.flat());
    const maxOffDiag = Math.max(
      1,
      ...confusion.matrix.flatMap((row, r) =>
        row.map((val, c) => (r === c ? 0 : val))
      )
    );

    const topErrors = confusion.matrix
      .flatMap((row, r) =>
        row.map((val, c) => ({
          r,
          c,
          count: val,
          actual: confusion.labels[r],
          predicted: confusion.labels[c],
          rowShare: rowTotals[r] > 0 ? val / rowTotals[r] : 0,
        }))
      )
      .filter((item) => item.r !== item.c && item.count > 0)
      .sort((a, b) => b.count - a.count)
      .slice(0, 4);

    return {
      n,
      rowTotals,
      colTotals,
      totalSamples,
      correctCount,
      errorCount,
      accuracy: totalSamples > 0 ? correctCount / totalSamples : 0,
      maxCell,
      maxOffDiag,
      topErrors,
    };
  }, [confusion]);

  const activeCell = hoveredCell ?? selectedCell;
  const activeDetail = useMemo(() => {
    if (!activeCell) return null;
    const { r, c } = activeCell;
    const count = confusion.matrix[r]?.[c] ?? 0;
    const actualLabel = confusion.labels[r] ?? `Class ${r}`;
    const predLabel = confusion.labels[c] ?? `Class ${c}`;
    const rowTotal = stats.rowTotals[r] ?? 0;
    const colTotal = stats.colTotals[c] ?? 0;
    const rowPct = rowTotal > 0 ? (count / rowTotal) * 100 : 0;
    const colPct = colTotal > 0 ? (count / colTotal) * 100 : 0;
    const allPct = stats.totalSamples > 0 ? (count / stats.totalSamples) * 100 : 0;
    const isDiag = r === c;

    return {
      count,
      actualLabel,
      predLabel,
      rowPct,
      colPct,
      allPct,
      isDiag,
    };
  }, [activeCell, confusion, stats]);

  const formatCellValue = (val: number, r: number): string => {
    if (mode === 'counts') return String(val);
    if (mode === 'row_pct') {
      const denom = stats.rowTotals[r] || 1;
      return `${((val / denom) * 100).toFixed(1)}%`;
    }
    const denom = stats.totalSamples || 1;
    return `${((val / denom) * 100).toFixed(1)}%`;
  };

  return (
    <div className="space-y-5">
      {/* Toolbar: KPI summary + Display mode toggle */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-4 text-xs">
          <div className="flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-[3px] bg-blue-600 dark:bg-blue-500" />
            <span className="text-[var(--text-muted)]">Correct:</span>
            <span className="font-mono font-semibold tabular-nums text-[var(--text-primary)]">
              {stats.correctCount} ({(stats.accuracy * 100).toFixed(1)}%)
            </span>
          </div>
          <div className="flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-[3px] bg-amber-600 dark:bg-amber-500" />
            <span className="text-[var(--text-muted)]">Errors:</span>
            <span className="font-mono font-semibold tabular-nums text-[var(--text-primary)]">
              {stats.errorCount} ({((1 - stats.accuracy) * 100).toFixed(1)}%)
            </span>
          </div>
        </div>

        <SegmentedControl
          layoutId="cm-display-mode"
          value={mode}
          onChange={setMode}
          ariaLabel="Confusion matrix display mode"
          options={[
            { value: 'counts', label: 'Counts' },
            { value: 'row_pct', label: 'Row %' },
            { value: 'all_pct', label: 'All %' },
          ]}
        />
      </div>

      {/* Heatmap Matrix with Row & Column Marginals */}
      <div className="overflow-x-auto pb-1">
        <table className="w-full min-w-[340px] border-separate border-spacing-1.5 text-center text-xs">
          <thead>
            <tr>
              <th className="p-1.5 text-left text-[11px] font-medium text-[var(--text-muted)] whitespace-nowrap">
                Actual ↓ / Pred →
              </th>
              {confusion.labels.map((lbl, c) => (
                <th
                  key={lbl}
                  className={`p-1.5 font-medium transition-colors duration-150 whitespace-nowrap ${
                    activeCell?.c === c
                      ? 'text-[var(--accent)]'
                      : 'text-[var(--text-secondary)]'
                  }`}
                >
                  {lbl}
                </th>
              ))}
              <th className="p-1.5 text-[11px] font-medium text-[var(--text-muted)] whitespace-nowrap">
                Total
              </th>
            </tr>
          </thead>
          <tbody>
            {confusion.matrix.map((row, r) => (
              <tr key={r}>
                <td
                  className={`p-1.5 text-left font-medium transition-colors duration-150 whitespace-nowrap ${
                    activeCell?.r === r
                      ? 'text-[var(--accent)]'
                      : 'text-[var(--text-secondary)]'
                  }`}
                >
                  {confusion.labels[r]}
                </td>
                {row.map((val, c) => {
                  const isDiag = r === c;
                  const ratio =
                    mode === 'row_pct'
                      ? val / Math.max(1, stats.rowTotals[r])
                      : mode === 'all_pct'
                        ? val / Math.max(1, stats.totalSamples)
                        : isDiag
                          ? val / stats.maxCell
                          : val / Math.max(1, stats.maxOffDiag);

                  const isActive = activeCell?.r === r && activeCell?.c === c;
                  const isCross =
                    activeCell !== null && (activeCell.r === r || activeCell.c === c) && !isActive;

                  const bg = isDiag
                    ? theme === 'dark'
                      ? `rgba(59, 130, 246, ${(0.18 + ratio * 0.68).toFixed(3)})`
                      : `rgba(37, 99, 235, ${(0.1 + ratio * 0.74).toFixed(3)})`
                    : val === 0
                      ? theme === 'dark'
                        ? 'rgba(255, 255, 255, 0.03)'
                        : 'rgba(15, 23, 42, 0.03)'
                      : theme === 'dark'
                        ? `rgba(245, 158, 11, ${(0.18 + ratio * 0.58).toFixed(3)})`
                        : `rgba(217, 119, 6, ${(0.14 + ratio * 0.58).toFixed(3)})`;

                  const textColor =
                    ratio > 0.52 && (isDiag || val > 0)
                      ? '#FFFFFF'
                      : 'var(--text-primary)';

                  return (
                    <td key={c} className="p-0">
                      <button
                        type="button"
                        onMouseEnter={() => setHoveredCell({ r, c })}
                        onMouseLeave={() => setHoveredCell(null)}
                        onFocus={() => setHoveredCell({ r, c })}
                        onBlur={() => setHoveredCell(null)}
                        onClick={() =>
                          setSelectedCell((prev) =>
                            prev && prev.r === r && prev.c === c ? null : { r, c }
                          )
                        }
                        aria-label={`Actual ${confusion.labels[r]}, Predicted ${confusion.labels[c]}: ${val} samples`}
                        className={`w-full rounded-lg py-3 px-3 font-mono tabular-nums transition-all duration-200 cursor-pointer flex flex-col items-center justify-center gap-0.5 border ${
                          isActive
                            ? 'scale-[1.04] border-[var(--text-primary)] shadow-sm z-10'
                            : isCross
                              ? 'border-[var(--accent)]/35'
                              : 'border-transparent hover:border-[var(--border-strong)] hover:scale-[1.025]'
                        }`}
                        style={{ backgroundColor: bg, color: textColor }}
                      >
                        <span className="text-sm font-semibold leading-none">
                          {formatCellValue(val, r)}
                        </span>
                        <span className="text-[10px] opacity-80 leading-none">
                          {mode === 'counts'
                            ? `${((val / Math.max(1, stats.rowTotals[r])) * 100).toFixed(0)}%`
                            : `n=${val}`}
                        </span>
                      </button>
                    </td>
                  );
                })}
                <td className="p-1.5 font-mono text-[11px] tabular-nums text-[var(--text-muted)]">
                  {stats.rowTotals[r]}
                </td>
              </tr>
            ))}
            <tr>
              <td className="p-1.5 text-left text-[11px] font-medium text-[var(--text-muted)]">
                Total
              </td>
              {stats.colTotals.map((ct, i) => (
                <td
                  key={i}
                  className="p-1.5 font-mono text-[11px] tabular-nums text-[var(--text-muted)]"
                >
                  {ct}
                </td>
              ))}
              <td className="p-1.5 font-mono text-[11px] font-semibold tabular-nums text-[var(--text-primary)]">
                {stats.totalSamples}
              </td>
            </tr>
          </tbody>
        </table>
      </div>

      {/* Interactive Cell Inspector */}
      <div className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-subtle)]/55 px-3.5 py-2.5 text-xs transition-all duration-200">
        {activeDetail ? (
          <div className="flex flex-wrap items-center justify-between gap-2 animate-fade-up">
            <div className="flex items-center gap-2">
              {activeDetail.isDiag ? (
                <CheckCircle2 className="h-4 w-4 text-blue-600 dark:text-blue-400 shrink-0" />
              ) : (
                <AlertCircle className="h-4 w-4 text-amber-600 dark:text-amber-400 shrink-0" />
              )}
              <span className="text-[var(--text-primary)]">
                <strong className="font-semibold">{activeDetail.count}</strong>{' '}
                {activeDetail.isDiag ? 'correctly classified as' : 'misclassified as'}{' '}
                <strong className="font-semibold">{activeDetail.predLabel}</strong>{' '}
                (actual: <strong className="font-semibold">{activeDetail.actualLabel}</strong>)
              </span>
            </div>
            <div className="flex items-center gap-3 font-mono text-[11px] tabular-nums text-[var(--text-muted)]">
              <span>{activeDetail.rowPct.toFixed(1)}% of actual</span>
              <span>{activeDetail.colPct.toFixed(1)}% of pred</span>
              <span>{activeDetail.allPct.toFixed(1)}% of total</span>
            </div>
          </div>
        ) : (
          <div className="text-[var(--text-muted)]">
            Hover or click any matrix cell to inspect row/column shares and per-class error attribution.
          </div>
        )}
      </div>

      {/* Top Confusion Pairs */}
      <div className="space-y-2">
        <div className="text-[11px] font-medium uppercase tracking-wider text-[var(--text-muted)]">
          Misclassification Breakdown
        </div>
        {stats.topErrors.length === 0 ? (
          <div className="flex items-center gap-2 rounded-lg border border-emerald-500/20 bg-emerald-500/5 px-3 py-2 text-xs text-emerald-700 dark:text-emerald-300">
            <CheckCircle2 className="h-3.5 w-3.5 shrink-0" />
            <span>Zero classification errors on this split — every sample matches its ground-truth label.</span>
          </div>
        ) : (
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
            {stats.topErrors.map((err) => (
              <button
                key={`${err.r}-${err.c}`}
                type="button"
                onClick={() => setSelectedCell({ r: err.r, c: err.c })}
                className="interactive-card flex items-center justify-between gap-2 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-3 py-2 text-left text-xs cursor-pointer"
              >
                <span className="text-[var(--text-secondary)] truncate">
                  {err.actual} <span className="text-[var(--text-muted)]">→</span> {err.predicted}
                </span>
                <span className="font-mono text-[11px] font-semibold tabular-nums text-amber-600 dark:text-amber-400 whitespace-nowrap">
                  {err.count} ({(err.rowShare * 100).toFixed(1)}%)
                </span>
              </button>
            ))}
          </div>
        )}
      </div>

      {/* Per-Class Scores Table with animated bars */}
      <div className="overflow-x-auto pt-1">
        <table className="w-full text-xs">
          <thead>
            <tr className="border-b border-[var(--border-hairline)] text-[var(--text-muted)]">
              <th className="py-1.5 text-left font-medium">Class</th>
              <th className="py-1.5 text-right font-medium">Precision</th>
              <th className="py-1.5 text-right font-medium">Recall</th>
              <th className="py-1.5 text-left font-medium pl-4 w-36">F1-Score</th>
              <th className="py-1.5 text-right font-medium">Support</th>
            </tr>
          </thead>
          <tbody className="font-mono tabular-nums">
            {confusion.perClass.map((row) => (
              <tr
                key={row.label}
                className="interactive-row border-b border-[var(--border-hairline)]/60"
              >
                <td className="py-2 font-sans font-medium text-[var(--text-primary)]">{row.label}</td>
                <td className="py-2 text-right">{(row.precision * 100).toFixed(1)}%</td>
                <td className="py-2 text-right">{(row.recall * 100).toFixed(1)}%</td>
                <td className="py-2 pl-4">
                  <div className="flex items-center gap-2">
                    <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-[var(--bg-subtle)]">
                      <motion.div
                        initial={{ width: 0 }}
                        animate={{ width: `${Math.max(2, row.f1 * 100)}%` }}
                        transition={{ duration: 0.45, ease: [0.22, 1, 0.36, 1] }}
                        className="h-full rounded-full bg-[var(--accent)]"
                      />
                    </div>
                    <span className="w-11 text-right text-[11px]">{(row.f1 * 100).toFixed(1)}%</span>
                  </div>
                </td>
                <td className="py-2 text-right text-[var(--text-muted)]">{row.support}</td>
              </tr>
            ))}
            <tr className="font-semibold text-[var(--text-primary)]">
              <td className="py-2.5 font-sans">Macro Avg</td>
              <td className="py-2.5 text-right">{(confusion.macroPrecision * 100).toFixed(1)}%</td>
              <td className="py-2.5 text-right">{(confusion.macroRecall * 100).toFixed(1)}%</td>
              <td className="py-2.5 pl-4">
                <div className="flex items-center gap-2">
                  <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-[var(--bg-subtle)]">
                    <motion.div
                      initial={{ width: 0 }}
                      animate={{ width: `${Math.max(2, confusion.macroF1 * 100)}%` }}
                      transition={{ duration: 0.45, ease: [0.22, 1, 0.36, 1] }}
                      className="h-full rounded-full bg-emerald-600 dark:bg-emerald-400"
                    />
                  </div>
                  <span className="w-11 text-right text-[11px]">
                    {(confusion.macroF1 * 100).toFixed(1)}%
                  </span>
                </div>
              </td>
              <td className="py-2.5 text-right text-[var(--text-muted)]">
                {stats.totalSamples}
              </td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>
  );
}
