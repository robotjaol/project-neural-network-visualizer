import React, { useEffect, useMemo, useState } from 'react';
import * as Dialog from '@radix-ui/react-dialog';
import { motion } from 'framer-motion';
import { Check, Copy, Download, Image as ImageIcon, X } from 'lucide-react';
import { toast } from 'sonner';
import type {
  ComputationalGraph,
  DatasetConfig,
  DatasetSplit,
  EpochMetrics,
  LayerInspectionData,
  TrainingConfig,
} from '../domain/types';
import {
  exportDatasetCsv,
  exportMetricsCsv,
  exportModelConfigJson,
  generateKerasCode,
} from '../engine/exporter';
import {
  downloadDiagramPng,
  renderDiagramToPng,
  type DiagramExportMode,
} from '../visualizations/exportDiagramPng';
import { SegmentedControl } from './ui/SegmentedControl';
import { Button } from './ui/Button';
import { LoadingSpinner, Skeleton } from './ui/Skeleton';

interface ExportModalProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  graph: ComputationalGraph;
  layers: LayerInspectionData[];
  dataset: DatasetSplit;
  datasetConfig: DatasetConfig;
  trainingConfig: TrainingConfig;
  history: EpochMetrics[];
  theme: 'light' | 'dark';
}

export function ExportModal({
  open,
  onOpenChange,
  graph,
  layers,
  dataset,
  datasetConfig,
  trainingConfig,
  history,
  theme,
}: ExportModalProps) {
  const [format, setFormat] = useState<'keras' | 'diagram_png' | 'json' | 'metrics_csv' | 'dataset_csv'>('keras');
  const [diagramMode, setDiagramMode] = useState<DiagramExportMode>('topology');
  const [diagramScale, setDiagramScale] = useState<'2' | '3' | '4'>('3');
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [previewDims, setPreviewDims] = useState<{ width: number; height: number } | null>(null);
  const [renderingPng, setRenderingPng] = useState(false);
  const [copied, setCopied] = useState(false);

  const content = useMemo(() => {
    if (format === 'diagram_png') return '';
    if (format === 'keras') return generateKerasCode(graph, datasetConfig, trainingConfig);
    if (format === 'json') return exportModelConfigJson(graph, datasetConfig, trainingConfig, history);
    if (format === 'metrics_csv') return exportMetricsCsv(history);
    return exportDatasetCsv(dataset);
  }, [format, graph, dataset, datasetConfig, trainingConfig, history]);

  useEffect(() => {
    if (!open || format !== 'diagram_png') return;
    let cancelled = false;
    setRenderingPng(true);
    setPreviewUrl(null);

    renderDiagramToPng({
      graph,
      layers,
      theme,
      mode: diagramMode,
      scale: Number(diagramScale),
    })
      .then((res) => {
        if (cancelled) return;
        setPreviewUrl(res.dataUrl);
        setPreviewDims({ width: res.width, height: res.height });
      })
      .catch((err) => {
        if (!cancelled) toast.error(err instanceof Error ? err.message : 'Could not render diagram PNG');
      })
      .finally(() => {
        if (!cancelled) setRenderingPng(false);
      });

    return () => {
      cancelled = true;
    };
  }, [open, format, graph, layers, theme, diagramMode, diagramScale]);

  const filename =
    format === 'diagram_png'
      ? `${graph.id}_${diagramMode}_${diagramScale}x.png`
      : format === 'keras'
        ? `${graph.id}_model.py`
        : format === 'json'
          ? `${graph.id}_config.json`
          : format === 'metrics_csv'
            ? `${graph.id}_metrics.csv`
            : `${datasetConfig.id}_dataset.csv`;

  const handleCopy = async () => {
    await navigator.clipboard.writeText(content);
    setCopied(true);
    toast.success('Copied to clipboard');
    setTimeout(() => setCopied(false), 1600);
  };

  const handleDownload = async () => {
    if (format === 'diagram_png') {
      try {
        setRenderingPng(true);
        const dims = await downloadDiagramPng({
          graph,
          layers,
          theme,
          mode: diagramMode,
          scale: Number(diagramScale),
        });
        toast.success(`Exported ${dims.width}×${dims.height}px PNG`);
      } catch (err) {
        toast.error(err instanceof Error ? err.message : 'PNG export failed');
      } finally {
        setRenderingPng(false);
      }
      return;
    }

    const blob = new Blob([content], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <Dialog.Root open={open} onOpenChange={onOpenChange}>
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 z-50 bg-black/35 backdrop-blur-xs transition-opacity duration-200" />
        <Dialog.Content asChild>
          <motion.div
            initial={{ opacity: 0, scale: 0.96, y: 8 }}
            animate={{ opacity: 1, scale: 1, y: 0 }}
            transition={{ duration: 0.22, ease: [0.22, 1, 0.36, 1] }}
            className="fixed left-1/2 top-1/2 z-50 flex max-h-[86vh] w-[min(960px,95vw)] -translate-x-1/2 -translate-y-1/2 flex-col overflow-hidden rounded-xl border border-[var(--border-strong)] bg-[var(--bg-surface)] shadow-2xl"
          >
            <div className="flex items-center justify-between border-b border-[var(--border-hairline)] px-5 py-3.5">
              <div>
                <Dialog.Title className="text-sm font-semibold text-[var(--text-primary)]">
                  Export Model, Diagram & Data
                </Dialog.Title>
                <Dialog.Description className="text-xs text-[var(--text-muted)]">
                  Reproducible code, high-resolution network diagrams, and schema-versioned configs.
                </Dialog.Description>
              </div>
              <Dialog.Close asChild>
                <Button variant="icon" size="icon" aria-label="Close export dialog">
                  <X className="h-4 w-4" />
                </Button>
              </Dialog.Close>
            </div>

            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border-hairline)] px-5 py-2.5 bg-[var(--bg-subtle)]/40">
              <SegmentedControl
                layoutId="export-format-tab"
                value={format}
                onChange={setFormat}
                ariaLabel="Export format"
                options={[
                  { value: 'keras', label: 'Keras (.py)' },
                  { value: 'diagram_png', label: 'Diagram (.png)' },
                  { value: 'json', label: 'Config (.json)' },
                  { value: 'metrics_csv', label: 'Metrics (.csv)' },
                  { value: 'dataset_csv', label: 'Dataset (.csv)' },
                ]}
              />
              <div className="flex items-center gap-2">
                {format !== 'diagram_png' && (
                  <Button variant="secondary" size="sm" onClick={handleCopy}>
                    {copied ? <Check className="h-3.5 w-3.5" /> : <Copy className="h-3.5 w-3.5" />}
                    {copied ? 'Copied' : 'Copy'}
                  </Button>
                )}
                <Button
                  variant="primary"
                  size="sm"
                  onClick={handleDownload}
                  disabled={format === 'diagram_png' && renderingPng}
                >
                  {format === 'diagram_png' && renderingPng ? (
                    <LoadingSpinner size="xs" />
                  ) : (
                    <Download className="h-3.5 w-3.5" />
                  )}
                  Download {filename}
                </Button>
              </div>
            </div>

            {format === 'diagram_png' ? (
              <div className="flex-1 overflow-auto bg-[var(--bg-canvas)] p-5 space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div className="flex items-center gap-2.5">
                    <span className="text-xs text-[var(--text-secondary)]">Diagram view:</span>
                    <SegmentedControl
                      layoutId="diagram-mode-tab"
                      value={diagramMode}
                      onChange={setDiagramMode}
                      ariaLabel="Diagram view mode"
                      options={[
                        { value: 'topology', label: 'Network Topology' },
                        { value: 'architecture', label: 'Architecture DAG' },
                      ]}
                    />
                  </div>
                  <div className="flex items-center gap-2.5">
                    <span className="text-xs text-[var(--text-secondary)]">Scale:</span>
                    <SegmentedControl
                      layoutId="diagram-scale-tab"
                      value={diagramScale}
                      onChange={setDiagramScale}
                      ariaLabel="PNG resolution scale"
                      options={[
                        { value: '2', label: '2× HD' },
                        { value: '3', label: '3× Crisp' },
                        { value: '4', label: '4× Print' },
                      ]}
                    />
                  </div>
                </div>

                <div className="rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-3 flex flex-col items-center justify-center min-h-[280px]">
                  {renderingPng || !previewUrl ? (
                    <div className="w-full space-y-3 p-4">
                      <div className="flex items-center justify-center gap-2 text-xs text-[var(--text-muted)]">
                        <LoadingSpinner size="sm" />
                        <span>Rasterizing high-resolution PNG...</span>
                      </div>
                      <Skeleton className="h-52 w-full rounded-xl" />
                    </div>
                  ) : (
                    <motion.img
                      key={previewUrl}
                      initial={{ opacity: 0, scale: 0.985 }}
                      animate={{ opacity: 1, scale: 1 }}
                      transition={{ duration: 0.25, ease: [0.22, 1, 0.36, 1] }}
                      src={previewUrl}
                      alt={`${graph.name} ${diagramMode} diagram preview`}
                      className="max-h-[380px] w-auto max-w-full rounded-lg border border-[var(--border-hairline)] object-contain"
                    />
                  )}
                </div>

                {previewDims && !renderingPng && (
                  <div className="flex items-center justify-between text-xs text-[var(--text-muted)] px-1">
                    <span className="inline-flex items-center gap-1.5">
                      <ImageIcon className="h-3.5 w-3.5" />
                      Matches active {theme} theme with crisp vector-to-PNG rasterization
                    </span>
                    <span className="font-mono tabular-nums text-[var(--text-secondary)]">
                      {previewDims.width} × {previewDims.height} px
                    </span>
                  </div>
                )}
              </div>
            ) : (
              <pre className="flex-1 overflow-auto bg-[var(--bg-canvas)] p-4 font-mono text-[11.5px] leading-relaxed text-[var(--text-primary)] animate-fade-up">
                <code>{content}</code>
              </pre>
            )}
          </motion.div>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}
