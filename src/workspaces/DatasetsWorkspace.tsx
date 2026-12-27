import React, { useRef, useState } from 'react';
import { Download, Shuffle, Upload } from 'lucide-react';
import { toast } from 'sonner';
import type {
  DatasetConfig,
  DatasetPresetId,
  DatasetSplit,
} from '../domain/types';
import { DATASET_PRESET_META } from '../domain/config';
import { parseCsvDataset } from '../datasets/generators';
import { exportDatasetCsv } from '../engine/exporter';
import { DecisionBoundaryCanvas } from '../visualizations/DecisionBoundaryCanvas';
import { HistogramChart } from '../visualizations/HeatmapMatrix';
import { SpatialFilterView } from '../visualizations/SpatialFilterView';
import { Button } from '../components/ui/Button';
import { SelectField, SliderField } from '../components/ui/ControlField';

interface DatasetsWorkspaceProps {
  dataset: DatasetSplit;
  datasetConfig: DatasetConfig;
  theme: 'light' | 'dark';
  onSelectPreset: (id: DatasetPresetId) => void;
  onDatasetChange: (patch: Partial<DatasetConfig>) => void;
}

export function DatasetsWorkspace({
  dataset,
  datasetConfig,
  theme,
  onSelectPreset,
  onDatasetChange,
}: DatasetsWorkspaceProps) {
  const fileRef = useRef<HTMLInputElement>(null);
  const [splitFilter, setSplitFilter] = useState<'all' | 'train' | 'val' | 'test'>('all');

  const visibleRows = dataset.all
    .filter((pt) => splitFilter === 'all' || pt.split === splitFilter)
    .slice(0, 24);

  const handleUploadCsv = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const text = await file.text();
    const parsed = parseCsvDataset(text);
    if (parsed.error) {
      toast.error(parsed.error);
      return;
    }
    onDatasetChange({
      name: file.name.replace(/\.csv$/i, ''),
      sampleCount: parsed.rows.length,
      customCsvData: {
        headers: parsed.headers,
        rows: parsed.rows,
        task: parsed.task,
      },
    });
    toast.success(`Imported ${parsed.rows.length} rows (${parsed.task})`);
  };

  const handleDownloadCsv = () => {
    const csv = exportDatasetCsv(dataset);
    const blob = new Blob([csv], { type: 'text/csv;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${datasetConfig.id}_dataset.csv`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const f0Values = dataset.all.map((p) => p.features[0] ?? 0);
  const f1Values = dataset.all.map((p) => p.features[1] ?? 0);

  return (
    <main className="flex-1 overflow-y-auto p-4 lg:p-6 max-w-[1360px] w-full mx-auto space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4 border-b border-[var(--border-hairline)] pb-4">
        <div>
          <h1 className="text-xl font-semibold tracking-tight text-[var(--text-primary)]">
            Datasets
          </h1>
          <p className="text-xs text-[var(--text-muted)] mt-1">
            Reproducible synthetic generators, normalization pipelines, train/validation/test splits, and CSV import/export.
          </p>
        </div>
        <div className="flex items-center gap-2">
          <input
            ref={fileRef}
            type="file"
            accept=".csv,text/csv"
            className="hidden"
            onChange={handleUploadCsv}
          />
          <Button variant="secondary" size="sm" onClick={() => fileRef.current?.click()}>
            <Upload className="h-3.5 w-3.5" />
            Import CSV
          </Button>
          <Button variant="secondary" size="sm" onClick={handleDownloadCsv}>
            <Download className="h-3.5 w-3.5" />
            Export CSV
          </Button>
        </div>
      </div>

      {/* Preset gallery */}
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
        {(Object.keys(DATASET_PRESET_META) as DatasetPresetId[]).map((id) => {
          const meta = DATASET_PRESET_META[id];
          const active = datasetConfig.id === id && !datasetConfig.customCsvData;
          return (
            <button
              key={id}
              type="button"
              onClick={() => onSelectPreset(id)}
              className={`interactive-card rounded-xl border p-3 text-left cursor-pointer ${
                active
                  ? 'border-[var(--accent)] bg-[var(--accent-soft)]'
                  : 'border-[var(--border-hairline)] bg-[var(--bg-surface)] hover:border-[var(--border-strong)]'
              }`}
            >
              <div className="text-[13px] font-semibold text-[var(--text-primary)]">
                {meta.name}
              </div>
              <div className="text-[11px] text-[var(--text-muted)] mt-0.5 line-clamp-2">
                {meta.shortDesc}
              </div>
              <div className="mt-2 font-mono text-[10px] text-[var(--text-muted)]">
                {meta.task} {meta.isSpatial ? '· 6×6 grid' : '· 2D'}
              </div>
            </button>
          );
        })}
      </div>

      {/* Configurator + Preview */}
      <div className="grid grid-cols-1 lg:grid-cols-[340px_1fr] gap-5 items-start">
        <div className="rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-4 space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="text-[13px] font-semibold text-[var(--text-primary)]">Generator Controls</h2>
            <Button
              variant="tertiary"
              size="sm"
              onClick={() => onDatasetChange({ seed: Math.floor(Math.random() * 99999) })}
            >
              <Shuffle className="h-3.5 w-3.5" />
              New Seed
            </Button>
          </div>

          <SliderField
            label="Sample Count"
            value={datasetConfig.sampleCount}
            min={60}
            max={1000}
            step={20}
            onChange={(v) => onDatasetChange({ sampleCount: v })}
          />
          <SliderField
            label="Noise Level"
            value={datasetConfig.noise}
            min={0}
            max={0.6}
            step={0.02}
            formatValue={(v) => v.toFixed(2)}
            onChange={(v) => onDatasetChange({ noise: v })}
          />
          {DATASET_PRESET_META[datasetConfig.id].supportsClasses && (
            <SliderField
              label="Number of Classes"
              value={datasetConfig.numClasses}
              min={2}
              max={4}
              step={1}
              onChange={(v) => onDatasetChange({ numClasses: v })}
            />
          )}
          <SliderField
            label="Train Ratio"
            value={datasetConfig.trainRatio}
            min={0.5}
            max={0.85}
            step={0.05}
            formatValue={(v) => `${Math.round(v * 100)}%`}
            onChange={(v) => onDatasetChange({ trainRatio: v })}
          />
          <SliderField
            label="Validation Ratio"
            value={datasetConfig.valRatio}
            min={0.05}
            max={Math.min(0.35, 0.95 - datasetConfig.trainRatio)}
            step={0.05}
            formatValue={(v) => `${Math.round(v * 100)}%`}
            onChange={(v) => onDatasetChange({ valRatio: v })}
          />
          <SelectField
            label="Normalization"
            value={datasetConfig.normalization}
            options={[
              { value: 'none', label: 'None (Raw)' },
              { value: 'zscore', label: 'Z-Score Standardization' },
              { value: 'minmax', label: 'Min-Max Scaling [-1, 1]' },
            ]}
            onChange={(v) => onDatasetChange({ normalization: v })}
          />
          <label className="block space-y-1">
            <span className="text-xs text-[var(--text-secondary)]">Random Seed</span>
            <input
              type="number"
              value={datasetConfig.seed}
              onChange={(e) => onDatasetChange({ seed: Math.max(1, Number(e.target.value) || 1) })}
              className="w-full h-8 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-canvas)] px-2.5 font-mono text-xs tabular-nums"
            />
          </label>
        </div>

        <div className="space-y-4">
          {dataset.stats.inputShape.length === 3 ? (
            <SpatialFilterView dataset={dataset} layers={[]} />
          ) : (
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4 items-start">
              <DecisionBoundaryCanvas
                dataset={dataset}
                boundary={null}
                theme={theme}
                showTest
                showVal
              />
              <div className="space-y-3">
                <HistogramChart values={f0Values} title="Feature 0 Distribution" />
                <HistogramChart
                  values={f1Values}
                  title="Feature 1 Distribution"
                  color={theme === 'dark' ? '#F59E0B' : '#D97706'}
                />
                <div className="rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-3.5 text-xs space-y-2">
                  <div className="font-medium text-[var(--text-primary)]">Split & Balance Summary</div>
                  <div className="flex justify-between font-mono tabular-nums">
                    <span className="font-sans text-[var(--text-muted)]">Train / Val / Test</span>
                    <span>
                      {dataset.stats.trainCount} / {dataset.stats.valCount} / {dataset.stats.testCount}
                    </span>
                  </div>
                  <div className="flex justify-between font-mono tabular-nums">
                    <span className="font-sans text-[var(--text-muted)]">Class Distribution</span>
                    <span>{dataset.stats.classCounts.join(' · ')}</span>
                  </div>
                </div>
              </div>
            </div>
          )}
        </div>
      </div>

      {/* Data table preview */}
      <div className="rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-surface)] overflow-hidden">
        <div className="flex items-center justify-between px-4 py-2.5 border-b border-[var(--border-hairline)]">
          <span className="text-[13px] font-medium text-[var(--text-primary)]">
            Sample Preview ({visibleRows.length} of {dataset.all.length})
          </span>
          <div className="flex items-center gap-1">
            {(['all', 'train', 'val', 'test'] as const).map((sp) => (
              <button
                key={sp}
                type="button"
                onClick={() => setSplitFilter(sp)}
                className={`px-2 py-1 rounded text-[11px] capitalize cursor-pointer ${
                  splitFilter === sp
                    ? 'bg-[var(--accent-soft)] text-[var(--accent)] font-medium'
                    : 'text-[var(--text-muted)] hover:text-[var(--text-primary)]'
                }`}
              >
                {sp}
              </button>
            ))}
          </div>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-xs">
            <thead>
              <tr className="border-b border-[var(--border-hairline)] text-[var(--text-muted)]">
                <th className="px-4 py-2 text-left font-medium">#</th>
                <th className="px-4 py-2 text-right font-medium">Feature 0</th>
                <th className="px-4 py-2 text-right font-medium">Feature 1</th>
                <th className="px-4 py-2 text-right font-medium">Label / Target</th>
                <th className="px-4 py-2 text-right font-medium">Split</th>
              </tr>
            </thead>
            <tbody className="font-mono tabular-nums">
              {visibleRows.map((pt, idx) => (
                <tr key={idx} className="border-b border-[var(--border-hairline)]/50 hover:bg-[var(--bg-hover)]">
                  <td className="px-4 py-1.5 text-[var(--text-muted)]">{idx}</td>
                  <td className="px-4 py-1.5 text-right">{(pt.features[0] ?? 0).toFixed(4)}</td>
                  <td className="px-4 py-1.5 text-right">{(pt.features[1] ?? 0).toFixed(4)}</td>
                  <td className="px-4 py-1.5 text-right">
                    {dataset.stats.task === 'regression' ? pt.label.toFixed(4) : pt.label}
                  </td>
                  <td className="px-4 py-1.5 text-right font-sans text-[var(--text-muted)] capitalize">
                    {pt.split}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </main>
  );
}
