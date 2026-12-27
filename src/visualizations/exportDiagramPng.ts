import type { ComputationalGraph, LayerInspectionData } from '../domain/types';
import { LAYER_REGISTRY } from '../engine/layers';
import { formatShape } from '../engine/tensor';

export type DiagramExportMode = 'topology' | 'architecture';

interface ExportDiagramOptions {
  graph: ComputationalGraph;
  layers?: LayerInspectionData[];
  theme: 'light' | 'dark';
  mode: DiagramExportMode;
  scale?: number;
}

function escapeXml(value: string): string {
  return value
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function getPalette(theme: 'light' | 'dark') {
  return theme === 'dark'
    ? {
        bg: '#0B0D11',
        card: '#12151C',
        subtle: '#181C25',
        border: 'rgba(255,255,255,0.12)',
        borderStrong: 'rgba(255,255,255,0.22)',
        textPrimary: '#F1F5F9',
        textSecondary: '#CBD5E1',
        textMuted: '#94A3B8',
        pos: '#60A5FA',
        neg: '#F59E0B',
        edgeNeutral: 'rgba(148,163,184,0.35)',
        fontSans: 'DM Sans, system-ui, -apple-system, sans-serif',
        fontMono: 'JetBrains Mono, ui-monospace, SFMono-Regular, monospace',
      }
    : {
        bg: '#F8F9FB',
        card: '#FFFFFF',
        subtle: '#F1F3F6',
        border: 'rgba(15,23,42,0.10)',
        borderStrong: 'rgba(15,23,42,0.20)',
        textPrimary: '#0F172A',
        textSecondary: '#475569',
        textMuted: '#64748B',
        pos: '#2563EB',
        neg: '#D97706',
        edgeNeutral: 'rgba(100,116,139,0.32)',
        fontSans: 'DM Sans, system-ui, -apple-system, sans-serif',
        fontMono: 'JetBrains Mono, ui-monospace, SFMono-Regular, monospace',
      };
}

/**
 * Generates a standalone SVG string for either the neural network topology
 * (weighted neurons & edges) or the computational graph DAG (layer boxes & shapes).
 */
export function buildDiagramSvg({
  graph,
  layers = [],
  theme,
  mode,
}: Omit<ExportDiagramOptions, 'scale'>): { svg: string; width: number; height: number } {
  const p = getPalette(theme);
  const totalParams = graph.nodes.reduce((sum, n) => sum + (n.paramCount ?? 0), 0);
  const title = escapeXml(`${graph.name} — ${mode === 'topology' ? 'Neural Network Topology' : 'Computational Graph DAG'}`);
  const subtitle = escapeXml(`${graph.nodes.length} layers · ${totalParams.toLocaleString()} params · ${graph.task} · TensorField`);

  if (mode === 'architecture' || layers.length === 0) {
    const nodeW = 188;
    const nodeH = 98;
    const gapX = 54;
    const padX = 48;
    const headerH = 72;
    const footerH = 44;

    const nodes = graph.nodes;
    const width = Math.max(820, padX * 2 + nodes.length * nodeW + Math.max(0, nodes.length - 1) * gapX);
    const height = headerH + 170 + footerH;

    const placed = new Map<string, { x: number; y: number }>();
    nodes.forEach((n, idx) => {
      placed.set(n.id, {
        x: padX + idx * (nodeW + gapX),
        y: headerH + 34,
      });
    });

    const edgesSvg = graph.edges
      .map((e) => {
        const src = placed.get(e.source);
        const dst = placed.get(e.target);
        if (!src || !dst) return '';
        const x1 = src.x + nodeW;
        const y1 = src.y + nodeH / 2;
        const x2 = dst.x;
        const y2 = dst.y + nodeH / 2;
        const mx = (x1 + x2) / 2;
        return `<path d="M ${x1} ${y1} C ${mx} ${y1}, ${mx} ${y2}, ${x2} ${y2}" fill="none" stroke="${p.pos}" stroke-opacity="0.72" stroke-width="2.2" marker-end="url(#tf-arrow)" />`;
      })
      .join('\n');

    const nodesSvg = nodes
      .map((n) => {
        const pos = placed.get(n.id)!;
        const plugin = LAYER_REGISTRY[n.type];
        const shapeLine = `${formatShape(n.inputShape)} → ${formatShape(n.outputShape)}`;
        const actLine = n.params.activation ? `${n.type} · ${n.params.activation}` : n.type;
        const accentColor =
          n.type === 'input' || n.type === 'output'
            ? p.pos
            : n.type === 'dropout' || n.type === 'batchnorm'
              ? p.neg
              : p.borderStrong;

        return `
          <g>
            <rect x="${pos.x}" y="${pos.y}" width="${nodeW}" height="${nodeH}" rx="12" fill="${p.card}" stroke="${accentColor}" stroke-width="1.5" />
            <rect x="${pos.x}" y="${pos.y}" width="${nodeW}" height="6" rx="12" fill="${accentColor}" opacity="0.22" />
            <text x="${pos.x + 14}" y="${pos.y + 26}" font-family="${p.fontMono}" font-size="10.5" fill="${p.textMuted}">${escapeXml(plugin.shortLabel.toUpperCase())}</text>
            <text x="${pos.x + 14}" y="${pos.y + 46}" font-family="${p.fontSans}" font-size="14" font-weight="600" fill="${p.textPrimary}">${escapeXml(n.name)}</text>
            <text x="${pos.x + 14}" y="${pos.y + 68}" font-family="${p.fontMono}" font-size="11" fill="${p.textSecondary}">${escapeXml(shapeLine)}</text>
            <text x="${pos.x + 14}" y="${pos.y + 85}" font-family="${p.fontSans}" font-size="10.5" fill="${p.textMuted}">${escapeXml(actLine)}</text>
            <text x="${pos.x + nodeW - 14}" y="${pos.y + 85}" text-anchor="end" font-family="${p.fontMono}" font-size="10.5" fill="${p.textSecondary}">${(n.paramCount ?? 0).toLocaleString()} p</text>
          </g>
        `;
      })
      .join('\n');

    const svg = `<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}">
  <defs>
    <marker id="tf-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 0 L 10 5 L 0 10 z" fill="${p.pos}" />
    </marker>
  </defs>
  <rect width="${width}" height="${height}" fill="${p.bg}" />
  <rect x="16" y="16" width="${width - 32}" height="${height - 32}" rx="16" fill="${p.card}" fill-opacity="0.55" stroke="${p.border}" stroke-width="1" />
  <text x="40" y="48" font-family="${p.fontSans}" font-size="17" font-weight="700" fill="${p.textPrimary}">${title}</text>
  <text x="40" y="68" font-family="${p.fontMono}" font-size="11" fill="${p.textMuted}">${subtitle}</text>
  ${edgesSvg}
  ${nodesSvg}
  <text x="${width - 40}" y="${height - 28}" text-anchor="end" font-family="${p.fontMono}" font-size="10" fill="${p.textMuted}">Exported from TensorField</text>
</svg>`;

    return { svg, width, height };
  }

  // Topology diagram mode
  const maxVisible = 10;
  const cols = layers.filter(
    (l) =>
      l.type === 'input' ||
      l.type === 'dense' ||
      l.type === 'output' ||
      l.type === 'conv2d' ||
      l.type === 'maxpool2d' ||
      l.type === 'avgpool2d' ||
      l.type === 'flatten'
  );
  const activeCols = cols.length > 0 ? cols : layers;
  const width = Math.max(820, activeCols.length * 168 + 100);
  const height = 430;
  const headerH = 74;
  const padX = 76;
  const padY = 48;
  const bodyTop = headerH + 16;
  const bodyH = height - bodyTop - 36;
  const colGap = activeCols.length > 1 ? (width - padX * 2) / (activeCols.length - 1) : 0;

  const nodeMeta = new Map(graph.nodes.map((n) => [n.id, n]));
  const columns = activeCols.map((layer, cIdx) => {
    const cx = activeCols.length === 1 ? width / 2 : padX + cIdx * colGap;
    const isSpatial = layer.outputShape.length === 3;
    const totalAvail = isSpatial ? layer.outputShape[2] : layer.outputShape[0] ?? 1;
    const count = Math.min(maxVisible, Math.max(1, totalAvail));
    const usableH = bodyH - padY * 2;
    const gap = count > 1 ? Math.min(34, usableH / (count - 1)) : 0;
    const startY = bodyTop + bodyH / 2 + 6 - ((count - 1) * gap) / 2;

    const nodes = Array.from({ length: count }, (_, i) => ({
      index: i,
      x: cx,
      y: startY + i * gap,
      activation: layer.lastActivations?.[i] ?? 0,
    }));

    return { layer, cx, nodes, truncated: totalAvail > count, totalAvail };
  });

  const linesSvg = columns
    .slice(0, -1)
    .map((srcCol, idx) => {
      const dstCol = columns[idx + 1];
      const W = dstCol.layer.weights;
      const isDenseEdge = (dstCol.layer.type === 'dense' || dstCol.layer.type === 'output') && W;
      return srcCol.nodes
        .flatMap((sNode) =>
          dstCol.nodes.map((dNode) => {
            const w = isDenseEdge ? W?.[dNode.index]?.[sNode.index] ?? 0 : 0.25;
            const mag = Math.min(1, Math.abs(w) / 2.2);
            const stroke = !isDenseEdge ? p.edgeNeutral : w >= 0 ? p.pos : p.neg;
            const opacity = isDenseEdge ? 0.16 + mag * 0.72 : 0.45;
            const strokeW = isDenseEdge ? 0.9 + mag * 2.5 : 1.1;
            return `<line x1="${sNode.x}" y1="${sNode.y}" x2="${dNode.x}" y2="${dNode.y}" stroke="${stroke}" stroke-opacity="${opacity.toFixed(3)}" stroke-width="${strokeW.toFixed(2)}" stroke-linecap="round" />`;
          })
        )
        .join('');
    })
    .join('\n');

  const colsSvg = columns
    .map((col) => {
      const meta = nodeMeta.get(col.layer.id);
      const actLabel = meta?.params.activation ? ` · ${meta.params.activation}` : '';
      const neuronsSvg = col.nodes
        .map((n) => {
          const a = Math.max(-1, Math.min(1, n.activation));
          const intensity = Math.min(0.85, Math.abs(a) * 0.75);
          const fill =
            a >= 0
              ? theme === 'dark'
                ? `rgba(96,165,250,${(0.16 + intensity).toFixed(3)})`
                : `rgba(37,99,235,${(0.1 + intensity * 0.8).toFixed(3)})`
              : theme === 'dark'
                ? `rgba(245,158,11,${(0.16 + intensity).toFixed(3)})`
                : `rgba(217,119,6,${(0.1 + intensity * 0.8).toFixed(3)})`;
          const textColor = intensity > 0.52 ? '#FFFFFF' : p.textPrimary;
          const shape =
            col.layer.outputShape.length === 3
              ? `<rect x="${n.x - 13}" y="${n.y - 13}" width="26" height="26" rx="5" fill="${fill}" stroke="${p.borderStrong}" stroke-width="1.3" />`
              : `<circle cx="${n.x}" cy="${n.y}" r="13.5" fill="${fill}" stroke="${p.borderStrong}" stroke-width="1.3" />`;
          return `${shape}<text x="${n.x}" y="${n.y + 3.5}" text-anchor="middle" font-family="${p.fontMono}" font-size="9" fill="${textColor}">${a.toFixed(1)}</text>`;
        })
        .join('\n');

      const truncLabel = col.truncated
        ? `<text x="${col.cx}" y="${height - 46}" text-anchor="middle" font-family="${p.fontMono}" font-size="10.5" fill="${p.textMuted}">+${col.totalAvail - col.nodes.length} more</text>`
        : '';

      return `
        <g>
          <text x="${col.cx}" y="${bodyTop + 16}" text-anchor="middle" font-family="${p.fontSans}" font-size="13" font-weight="600" fill="${p.textPrimary}">${escapeXml(col.layer.name)}</text>
          <text x="${col.cx}" y="${bodyTop + 32}" text-anchor="middle" font-family="${p.fontMono}" font-size="10.5" fill="${p.textMuted}">${escapeXml(formatShape(col.layer.outputShape) + actLabel)}</text>
          ${neuronsSvg}
          ${truncLabel}
        </g>
      `;
    })
    .join('\n');

  const svg = `<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}">
  <rect width="${width}" height="${height}" fill="${p.bg}" />
  <rect x="16" y="16" width="${width - 32}" height="${height - 32}" rx="16" fill="${p.card}" stroke="${p.border}" stroke-width="1" />
  <text x="40" y="48" font-family="${p.fontSans}" font-size="17" font-weight="700" fill="${p.textPrimary}">${title}</text>
  <text x="40" y="67" font-family="${p.fontMono}" font-size="11" fill="${p.textMuted}">${subtitle}</text>
  ${linesSvg}
  ${colsSvg}
  <g transform="translate(40, ${height - 26})">
    <circle cx="0" cy="-3" r="4" fill="${p.pos}" />
    <text x="10" y="0" font-family="${p.fontSans}" font-size="10.5" fill="${p.textMuted}">Positive weight / activation</text>
    <circle cx="195" cy="-3" r="4" fill="${p.neg}" />
    <text x="205" y="0" font-family="${p.fontSans}" font-size="10.5" fill="${p.textMuted}">Negative weight / activation</text>
  </g>
  <text x="${width - 40}" y="${height - 26}" text-anchor="end" font-family="${p.fontMono}" font-size="10" fill="${p.textMuted}">Exported from TensorField</text>
</svg>`;

  return { svg, width, height };
}

/**
 * Renders the diagram SVG onto an offscreen high-DPI canvas and returns a PNG Blob + data URL.
 */
export async function renderDiagramToPng(options: ExportDiagramOptions): Promise<{
  blob: Blob;
  dataUrl: string;
  width: number;
  height: number;
}> {
  const scale = Math.max(1, Math.min(4, options.scale ?? 3));
  const { svg, width, height } = buildDiagramSvg(options);

  const svgBlob = new Blob([svg], { type: 'image/svg+xml;charset=utf-8' });
  const svgUrl = URL.createObjectURL(svgBlob);

  try {
    const img = await new Promise<HTMLImageElement>((resolve, reject) => {
      const image = new Image();
      image.decoding = 'async';
      image.onload = () => resolve(image);
      image.onerror = () => reject(new Error('Failed to rasterize SVG diagram.'));
      image.src = svgUrl;
    });

    const outW = Math.round(width * scale);
    const outH = Math.round(height * scale);
    const canvas = document.createElement('canvas');
    canvas.width = outW;
    canvas.height = outH;

    const ctx = canvas.getContext('2d');
    if (!ctx) throw new Error('Canvas 2D context is unavailable.');

    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(img, 0, 0, outW, outH);

    const blob = await new Promise<Blob>((resolve, reject) => {
      canvas.toBlob(
        (b) => (b ? resolve(b) : reject(new Error('Failed to encode PNG image.'))),
        'image/png',
        1.0
      );
    });
    const dataUrl = canvas.toDataURL('image/png', 1.0);
    return { blob, dataUrl, width: outW, height: outH };
  } finally {
    URL.revokeObjectURL(svgUrl);
  }
}

export async function downloadDiagramPng(options: ExportDiagramOptions): Promise<{ width: number; height: number }> {
  const result = await renderDiagramToPng(options);
  const url = URL.createObjectURL(result.blob);
  const a = document.createElement('a');
  const slug = options.graph.id.replace(/[^a-z0-9_-]/gi, '_');
  const scale = Math.max(1, Math.min(4, options.scale ?? 3));
  a.href = url;
  a.download = `${slug}_${options.mode}_${scale}x.png`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
  return { width: result.width, height: result.height };
}
