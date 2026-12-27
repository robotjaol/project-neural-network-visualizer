import React, { useEffect, useRef, useState } from 'react';
import type { BoundaryGridPayload, DatasetSplit } from '../domain/types';
import { CLASS_COLORS, CLASS_COLORS_DARK } from '../domain/config';

interface DecisionBoundaryCanvasProps {
  dataset: DatasetSplit;
  boundary: BoundaryGridPayload | null;
  theme: 'light' | 'dark';
  showTest?: boolean;
  showVal?: boolean;
  showContours?: boolean;
  height?: number;
  className?: string;
}

function hexToRgb(hex: string): [number, number, number] {
  const clean = hex.replace('#', '');
  const n = parseInt(clean, 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

export function DecisionBoundaryCanvas({
  dataset,
  boundary,
  theme,
  showTest = true,
  showVal = true,
  showContours = true,
  className = '',
}: DecisionBoundaryCanvasProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [hoverInfo, setHoverInfo] = useState<{
    x1: number;
    x2: number;
    label: string;
    px: number;
    py: number;
  } | null>(null);

  const palette = theme === 'dark' ? CLASS_COLORS_DARK : CLASS_COLORS;
  const domain = boundary?.domain ?? [-4.6, 4.6];
  const [dMin, dMax] = domain;

  useEffect(() => {
    const canvas = canvasRef.current;
    const container = containerRef.current;
    if (!canvas || !container) return;

    const size = Math.max(220, Math.floor(container.clientWidth));
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    canvas.width = size * dpr;
    canvas.height = size * dpr;
    canvas.style.width = `${size}px`;
    canvas.style.height = `${size}px`;

    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const bgHex = theme === 'dark' ? '#12151C' : '#FFFFFF';
    ctx.fillStyle = bgHex;
    ctx.fillRect(0, 0, size, size);

    // 1. Render smooth decision boundary heatmap
    if (boundary && boundary.grid.length > 0 && dataset.stats.inputShape.length !== 3) {
      const gs = boundary.gridSize;
      const offscreen = document.createElement('canvas');
      offscreen.width = gs;
      offscreen.height = gs;
      const octx = offscreen.getContext('2d');
      if (octx) {
        const img = octx.createImageData(gs, gs);
        const neutral: [number, number, number] = theme === 'dark' ? [24, 28, 37] : [248, 249, 251];
        const rgbPalette = palette.map(hexToRgb);

        for (let r = 0; r < gs; r++) {
          for (let c = 0; c < gs; c++) {
            const pIdx = (r * gs + c) * 4;
            let R = neutral[0];
            let G = neutral[1];
            let B = neutral[2];

            if (boundary.task === 'multiclass') {
              const k = boundary.numClasses;
              const base = (r * gs + c) * k;
              let bestC = 0;
              let bestP = boundary.grid[base];
              for (let cls = 1; cls < k; cls++) {
                if (boundary.grid[base + cls] > bestP) {
                  bestP = boundary.grid[base + cls];
                  bestC = cls;
                }
              }
              const rgb = rgbPalette[bestC % rgbPalette.length];
              const strength = Math.max(0.08, Math.min(0.62, bestP * 0.65));
              R = lerp(neutral[0], rgb[0], strength);
              G = lerp(neutral[1], rgb[1], strength);
              B = lerp(neutral[2], rgb[2], strength);
            } else {
              const raw = boundary.grid[r * gs + c];
              const t =
                boundary.task === 'regression'
                  ? Math.max(0, Math.min(1, (raw + 1.2) / 2.4))
                  : Math.max(0, Math.min(1, raw));
              if (t >= 0.5) {
                const amt = (t - 0.5) * 2;
                const rgb = rgbPalette[1];
                const strength = amt * (theme === 'dark' ? 0.55 : 0.45);
                R = lerp(neutral[0], rgb[0], strength);
                G = lerp(neutral[1], rgb[1], strength);
                B = lerp(neutral[2], rgb[2], strength);
              } else {
                const amt = (0.5 - t) * 2;
                const rgb = rgbPalette[0];
                const strength = amt * (theme === 'dark' ? 0.55 : 0.45);
                R = lerp(neutral[0], rgb[0], strength);
                G = lerp(neutral[1], rgb[1], strength);
                B = lerp(neutral[2], rgb[2], strength);
              }
            }

            img.data[pIdx] = R;
            img.data[pIdx + 1] = G;
            img.data[pIdx + 2] = B;
            img.data[pIdx + 3] = 255;
          }
        }
        octx.putImageData(img, 0, 0);
        ctx.imageSmoothingEnabled = true;
        ctx.imageSmoothingQuality = 'high';
        ctx.drawImage(offscreen, 0, 0, size, size);

        // Crisp connected p=0.5 contour via marching squares
        if (showContours && boundary.task === 'binary') {
          const cellW = size / (gs - 1);
          ctx.strokeStyle = theme === 'dark' ? 'rgba(241,245,249,0.52)' : 'rgba(15,23,42,0.42)';
          ctx.lineWidth = 1.35;
          ctx.lineCap = 'round';
          ctx.beginPath();
          for (let r = 0; r < gs - 1; r++) {
            for (let c = 0; c < gs - 1; c++) {
              const tl = boundary.grid[r * gs + c] - 0.5;
              const tr = boundary.grid[r * gs + c + 1] - 0.5;
              const br = boundary.grid[(r + 1) * gs + c + 1] - 0.5;
              const bl = boundary.grid[(r + 1) * gs + c] - 0.5;
              const pts: [number, number][] = [];
              if (tl * tr < 0) {
                const t = tl / (tl - tr);
                pts.push([(c + t) * cellW, r * cellW]);
              }
              if (tr * br < 0) {
                const t = tr / (tr - br);
                pts.push([(c + 1) * cellW, (r + t) * cellW]);
              }
              if (br * bl < 0) {
                const t = bl / (bl - br);
                pts.push([(c + t) * cellW, (r + 1) * cellW]);
              }
              if (bl * tl < 0) {
                const t = tl / (tl - bl);
                pts.push([c * cellW, (r + t) * cellW]);
              }
              if (pts.length === 2) {
                ctx.moveTo(pts[0][0], pts[0][1]);
                ctx.lineTo(pts[1][0], pts[1][1]);
              } else if (pts.length === 4) {
                ctx.moveTo(pts[0][0], pts[0][1]);
                ctx.lineTo(pts[1][0], pts[1][1]);
                ctx.moveTo(pts[2][0], pts[2][1]);
                ctx.lineTo(pts[3][0], pts[3][1]);
              }
            }
          }
          ctx.stroke();
        }
      }
    }

    // 2. Subtle coordinate grid & axes
    ctx.strokeStyle = theme === 'dark' ? 'rgba(255,255,255,0.06)' : 'rgba(15,23,42,0.06)';
    ctx.lineWidth = 1;
    const ticks = [-4, -2, 0, 2, 4];
    const toPxX = (x: number) => ((x - dMin) / (dMax - dMin)) * size;
    const toPxY = (y: number) => ((dMax - y) / (dMax - dMin)) * size;

    for (const t of ticks) {
      const px = toPxX(t);
      const py = toPxY(t);
      ctx.beginPath();
      ctx.moveTo(px, 0);
      ctx.lineTo(px, size);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(0, py);
      ctx.lineTo(size, py);
      ctx.stroke();
    }

    // Axes crosshair
    ctx.strokeStyle = theme === 'dark' ? 'rgba(255,255,255,0.14)' : 'rgba(15,23,42,0.14)';
    ctx.beginPath();
    ctx.moveTo(toPxX(0), 0);
    ctx.lineTo(toPxX(0), size);
    ctx.moveTo(0, toPxY(0));
    ctx.lineTo(size, toPxY(0));
    ctx.stroke();

    // 3. Draw data points (circles = train, diamonds = val, hollow-ring squares = test)
    const strokeCol = theme === 'dark' ? '#0B0D11' : '#FFFFFF';
    for (const pt of dataset.all) {
      if (pt.split === 'test' && !showTest) continue;
      if (pt.split === 'val' && !showVal) continue;
      const x1 = pt.rawX[0] ?? 0;
      const x2 = pt.rawX[1] ?? 0;
      const px = toPxX(x1);
      const py = toPxY(x2);

      let color: string = palette[0];
      if (dataset.stats.task === 'regression') {
        const t = Math.max(0, Math.min(1, (pt.label + 1.2) / 2.4));
        const a = hexToRgb(palette[0]);
        const b = hexToRgb(palette[1]);
        color = `rgb(${Math.round(lerp(a[0], b[0], t))},${Math.round(lerp(a[1], b[1], t))},${Math.round(lerp(a[2], b[2], t))})`;
      } else {
        const cls = Math.max(0, Math.min(palette.length - 1, Math.round(pt.label)));
        color = palette[cls];
      }

      ctx.fillStyle = color;
      ctx.strokeStyle = strokeCol;
      ctx.lineWidth = pt.split === 'train' ? 1.25 : 1.5;

      if (pt.split === 'train') {
        ctx.beginPath();
        ctx.arc(px, py, 3.8, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
      } else if (pt.split === 'val') {
        ctx.beginPath();
        ctx.moveTo(px, py - 4.5);
        ctx.lineTo(px + 4.5, py);
        ctx.lineTo(px, py + 4.5);
        ctx.lineTo(px - 4.5, py);
        ctx.closePath();
        ctx.fill();
        ctx.stroke();
      } else {
        // Test sample: crisp square with dark ring
        ctx.fillRect(px - 3.6, py - 3.6, 7.2, 7.2);
        ctx.strokeStyle = theme === 'dark' ? '#F8FAFC' : '#0F172A';
        ctx.lineWidth = 1.2;
        ctx.strokeRect(px - 3.6, py - 3.6, 7.2, 7.2);
      }
    }

    // Tick labels
    ctx.fillStyle = theme === 'dark' ? 'rgba(148,163,184,0.75)' : 'rgba(71,85,105,0.75)';
    ctx.font = '10px "JetBrains Mono", monospace';
    ctx.textAlign = 'center';
    for (const t of [-4, -2, 2, 4]) {
      ctx.fillText(String(t), toPxX(t), size - 5);
    }
    ctx.textAlign = 'left';
    for (const t of [-2, 2, 4]) {
      ctx.fillText(String(t), 5, toPxY(t) + 3);
    }
  }, [dataset, boundary, theme, showTest, showVal, showContours, palette, dMin, dMax]);

  const handleMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const px = e.clientX - rect.left;
    const py = e.clientY - rect.top;
    const x1 = dMin + (px / rect.width) * (dMax - dMin);
    const x2 = dMax - (py / rect.height) * (dMax - dMin);
    let label = '—';
    if (boundary && boundary.grid.length > 0) {
      const gs = boundary.gridSize;
      const c = Math.max(0, Math.min(gs - 1, Math.round((px / rect.width) * (gs - 1))));
      const r = Math.max(0, Math.min(gs - 1, Math.round((py / rect.height) * (gs - 1))));
      if (boundary.task === 'multiclass') {
        const k = boundary.numClasses;
        const base = (r * gs + c) * k;
        let bestC = 0;
        let bestP = boundary.grid[base];
        for (let i = 1; i < k; i++) {
          if (boundary.grid[base + i] > bestP) {
            bestP = boundary.grid[base + i];
            bestC = i;
          }
        }
        label = `C${bestC} ${(bestP * 100).toFixed(1)}%`;
      } else if (boundary.task === 'regression') {
        label = `ŷ ${boundary.grid[r * gs + c].toFixed(3)}`;
      } else {
        const p = boundary.grid[r * gs + c];
        label = `P(1) ${(p * 100).toFixed(1)}%`;
      }
    }
    setHoverInfo({ x1, x2, label, px, py });
  };

  return (
    <div
      ref={containerRef}
      className={`relative w-full aspect-square max-w-[460px] mx-auto select-none overflow-hidden rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-surface)] ${className}`}
    >
      <canvas
        ref={canvasRef}
        data-testid="decision-boundary-canvas"
        onMouseMove={handleMouseMove}
        onMouseLeave={() => setHoverInfo(null)}
        className="block h-full w-full cursor-crosshair"
      />
      {hoverInfo && (
        <div
          className="pointer-events-none absolute top-2.5 left-2.5 rounded-md border border-[var(--border-strong)] glass-surface px-2 py-1 font-mono text-[11px] tabular-nums text-[var(--text-primary)] shadow-sm"
        >
          ({hoverInfo.x1.toFixed(2)}, {hoverInfo.x2.toFixed(2)}) · {hoverInfo.label}
        </div>
      )}
    </div>
  );
}
