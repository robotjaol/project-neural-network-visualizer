import React, { useMemo, useState } from 'react';

export interface ChartSeries {
  id: string;
  label: string;
  color: string;
  dashed?: boolean;
  values: { x: number; y: number }[];
}

interface MetricsChartProps {
  title: string;
  series: ChartSeries[];
  yLabel?: string;
  xLabel?: string;
  formatY?: (v: number) => string;
  height?: number;
  yMaxClamp?: number;
  className?: string;
}

export function MetricsChart({
  title,
  series,
  formatY = (v) => v.toFixed(3),
  height = 176,
  yMaxClamp,
  className = '',
}: MetricsChartProps) {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  const w = 440;
  const h = height;
  const pad = { top: 10, right: 12, bottom: 22, left: 46 };
  const plotW = w - pad.left - pad.right;
  const plotH = h - pad.top - pad.bottom;

  const bounds = useMemo(() => {
    const allPts = series.flatMap((s) => s.values).filter((p) => Number.isFinite(p.y));
    if (allPts.length === 0) {
      return { xMin: 0, xMax: 10, yMin: 0, yMax: 1, hasData: false };
    }
    let xMin = allPts[0].x;
    let xMax = allPts[0].x;
    let yMin = allPts[0].y;
    let yMax = allPts[0].y;
    for (const p of allPts) {
      if (p.x < xMin) xMin = p.x;
      if (p.x > xMax) xMax = p.x;
      if (p.y < yMin) yMin = p.y;
      if (p.y > yMax) yMax = p.y;
    }
    if (xMax === xMin) xMax = xMin + 1;
    const ySpan = yMax - yMin;
    if (ySpan < 1e-6) {
      yMin = Math.max(0, yMin - 0.1);
      yMax = yMax + 0.1;
    } else {
      yMin = Math.max(0, yMin - ySpan * 0.08);
      yMax = yMax + ySpan * 0.08;
    }
    if (yMaxClamp !== undefined && yMax > yMaxClamp) {
      yMax = yMaxClamp;
    }
    return { xMin, xMax, yMin, yMax, hasData: true };
  }, [series, yMaxClamp]);

  const toX = (x: number) => pad.left + ((x - bounds.xMin) / (bounds.xMax - bounds.xMin)) * plotW;
  const toY = (y: number) => pad.top + (1 - (y - bounds.yMin) / (bounds.yMax - bounds.yMin)) * plotH;

  const primarySeries = series[0]?.values ?? [];
  const hoveredX = hoverIdx !== null && primarySeries[hoverIdx] ? primarySeries[hoverIdx].x : null;

  return (
    <div className={`panel-surface rounded-xl p-3 ${className}`}>
      <div className="mb-2 flex flex-wrap items-center justify-between gap-x-3 gap-y-1">
        <span className="text-xs font-semibold text-[var(--text-primary)] whitespace-nowrap">{title}</span>
        <div className="flex flex-wrap items-center gap-x-3 gap-y-0.5">
          {series.map((s) => {
            const latest =
              hoverIdx !== null && s.values[hoverIdx]
                ? s.values[hoverIdx].y
                : s.values[s.values.length - 1]?.y;
            return (
              <div key={s.id} className="flex items-center gap-1 text-[11px] whitespace-nowrap">
                <span
                  className="inline-block h-0.5 w-2.5 rounded-full shrink-0"
                  style={{
                    backgroundColor: s.color,
                  }}
                />
                <span className="text-[var(--text-muted)]">{s.label}</span>
                {latest !== undefined && Number.isFinite(latest) && (
                  <span className="font-mono tabular-nums text-[var(--text-primary)]">
                    {formatY(latest)}
                  </span>
                )}
              </div>
            );
          })}
        </div>
      </div>

      {!bounds.hasData ? (
        <div
          className="flex items-center justify-center rounded-lg bg-[var(--bg-subtle)]/50 text-xs text-[var(--text-muted)]"
          style={{ height: `${height - 20}px` }}
        >
          Press Train or Step to record live curves
        </div>
      ) : (
        <svg
          viewBox={`0 0 ${w} ${h}`}
          className="w-full h-auto overflow-visible"
          onMouseLeave={() => setHoverIdx(null)}
          onMouseMove={(e) => {
            if (primarySeries.length === 0) return;
            const rect = e.currentTarget.getBoundingClientRect();
            const relX = ((e.clientX - rect.left) / rect.width) * w - pad.left;
            const frac = Math.max(0, Math.min(1, relX / plotW));
            const idx = Math.round(frac * (primarySeries.length - 1));
            setHoverIdx(idx);
          }}
        >
          {/* Horizontal grid ticks */}
          {[0, 0.5, 1].map((t) => {
            const yVal = bounds.yMin + t * (bounds.yMax - bounds.yMin);
            const yPx = toY(yVal);
            return (
              <g key={t}>
                <line
                  x1={pad.left}
                  y1={yPx}
                  x2={w - pad.right}
                  y2={yPx}
                  stroke="var(--border-hairline)"
                  strokeWidth={1}
                />
                <text
                  x={pad.left - 6}
                  y={yPx + 3}
                  textAnchor="end"
                  className="font-mono text-[9.5px] fill-[var(--text-muted)] tabular-nums"
                >
                  {formatY(yVal)}
                </text>
              </g>
            );
          })}

          {/* X-axis bounds */}
          <text
            x={pad.left}
            y={h - 6}
            className="font-mono text-[9.5px] fill-[var(--text-muted)] tabular-nums"
          >
            ep {Math.round(bounds.xMin)}
          </text>
          <text
            x={w - pad.right}
            y={h - 6}
            textAnchor="end"
            className="font-mono text-[9.5px] fill-[var(--text-muted)] tabular-nums"
          >
            ep {Math.round(bounds.xMax)}
          </text>

          {/* Lines */}
          {series.map((s) => {
            const valid = s.values.filter((p) => Number.isFinite(p.y));
            if (valid.length === 0) return null;
            const d = valid
              .map((p, i) => `${i === 0 ? 'M' : 'L'} ${toX(p.x).toFixed(1)} ${toY(p.y).toFixed(1)}`)
              .join(' ');
            return (
              <path
                key={s.id}
                d={d}
                fill="none"
                stroke={s.color}
                strokeWidth={1.85}
                strokeDasharray={s.dashed ? '4 3' : undefined}
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            );
          })}

          {/* Hover crosshair */}
          {hoveredX !== null && (
            <line
              x1={toX(hoveredX)}
              y1={pad.top}
              x2={toX(hoveredX)}
              y2={h - pad.bottom}
              stroke="var(--border-strong)"
              strokeWidth={1}
              strokeDasharray="2 2"
            />
          )}
        </svg>
      )}
    </div>
  );
}
