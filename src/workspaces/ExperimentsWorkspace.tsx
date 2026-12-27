import React, { useMemo, useRef, useState } from 'react';
import {
  Copy,
  Download,
  GitBranch,
  Play,
  Save,
  Trash2,
  Upload,
} from 'lucide-react';
import { toast } from 'sonner';
import type { ExperimentRecord } from '../domain/types';
import { EXPERIMENT_CURVE_COLORS } from '../domain/config';
import { diffExperiments } from '../services/experiments';
import { exportExperimentJson } from '../engine/exporter';
import { MetricsChart } from '../visualizations/MetricsChart';
import { Button } from '../components/ui/Button';

interface ExperimentsWorkspaceProps {
  experiments: ExperimentRecord[];
  currentEpoch: number;
  onSaveCurrent: (name?: string) => void;
  onLoadExperiment: (exp: ExperimentRecord) => void;
  onDuplicateExperiment: (exp: ExperimentRecord) => void;
  onBranchExperiment: (exp: ExperimentRecord) => void;
  onDeleteExperiment: (id: string) => void;
  onImportExperiment: (exp: ExperimentRecord) => void;
}

export function ExperimentsWorkspace({
  experiments,
  currentEpoch,
  onSaveCurrent,
  onLoadExperiment,
  onDuplicateExperiment,
  onBranchExperiment,
  onDeleteExperiment,
  onImportExperiment,
}: ExperimentsWorkspaceProps) {
  const [nameInput, setNameInput] = useState('');
  const [selectedIds, setSelectedIds] = useState<string[]>([]);
  const fileRef = useRef<HTMLInputElement>(null);

  const toggleSelect = (id: string) => {
    setSelectedIds((prev) =>
      prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id].slice(-4)
    );
  };

  const compared = useMemo(
    () => experiments.filter((e) => selectedIds.includes(e.id)),
    [experiments, selectedIds]
  );

  const diffItems = useMemo(
    () => (compared.length >= 2 ? diffExperiments(compared[0], compared[1]) : []),
    [compared]
  );

  const handleSave = () => {
    onSaveCurrent(nameInput.trim() || undefined);
    setNameInput('');
  };

  const handleDownloadExp = (exp: ExperimentRecord) => {
    const json = exportExperimentJson(exp);
    const blob = new Blob([json], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${exp.name.toLowerCase().replace(/[^a-z0-9]+/g, '_')}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleImportJson = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    try {
      const parsed = JSON.parse(await file.text()) as ExperimentRecord;
      if (!parsed.graph || !parsed.datasetConfig || !parsed.trainingConfig) {
        toast.error('Invalid experiment JSON format.');
        return;
      }
      onImportExperiment(parsed);
      toast.success(`Imported experiment "${parsed.name}"`);
    } catch {
      toast.error('Could not parse JSON file.');
    }
  };

  return (
    <main className="flex-1 overflow-y-auto p-4 lg:p-6 max-w-[1360px] w-full mx-auto space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4 border-b border-[var(--border-hairline)] pb-4">
        <div>
          <h1 className="text-xl font-semibold tracking-tight text-[var(--text-primary)]">
            Experiments
          </h1>
          <p className="text-xs text-[var(--text-muted)] mt-1">
            Save reproducible runs, compare overlaid loss curves, inspect configuration diffs, branch, and export JSON records.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <input
            type="text"
            value={nameInput}
            onChange={(e) => setNameInput(e.target.value)}
            placeholder="Experiment name..."
            className="h-8 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-3 text-xs outline-none focus:border-[var(--accent)]"
          />
          <Button variant="primary" size="sm" onClick={handleSave}>
            <Save className="h-3.5 w-3.5" />
            Save Run (ep {currentEpoch})
          </Button>
          <input
            ref={fileRef}
            type="file"
            accept=".json,application/json"
            className="hidden"
            onChange={handleImportJson}
          />
          <Button variant="secondary" size="sm" onClick={() => fileRef.current?.click()}>
            <Upload className="h-3.5 w-3.5" />
            Import JSON
          </Button>
        </div>
      </div>

      {/* Comparison charts & diff when >= 2 selected */}
      {compared.length >= 2 && (
        <div className="space-y-4">
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <MetricsChart
              title="Validation Loss Comparison"
              series={compared.map((exp, idx) => ({
                id: exp.id,
                label: exp.name,
                color: EXPERIMENT_CURVE_COLORS[idx % EXPERIMENT_CURVE_COLORS.length],
                values: exp.history.map((m) => ({ x: m.epoch, y: m.valLoss })),
              }))}
              formatY={(v) => v.toFixed(3)}
              height={190}
            />
            <MetricsChart
              title="Validation Metric Comparison"
              series={compared.map((exp, idx) => ({
                id: exp.id,
                label: exp.name,
                color: EXPERIMENT_CURVE_COLORS[idx % EXPERIMENT_CURVE_COLORS.length],
                values: exp.history.map((m) => ({ x: m.epoch, y: m.valAcc })),
              }))}
              formatY={(v) => `${(v * 100).toFixed(1)}%`}
              yMaxClamp={1}
              height={190}
            />
          </div>

          <div className="rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-surface)] overflow-hidden">
            <div className="px-4 py-2.5 border-b border-[var(--border-hairline)] text-[13px] font-medium">
              Configuration Diff: {compared[0].name} vs {compared[1].name}
            </div>
            {diffItems.length === 0 ? (
              <div className="px-4 py-4 text-xs text-[var(--text-muted)]">
                Configurations are identical (same architecture, dataset, and hyperparameters).
              </div>
            ) : (
              <table className="w-full text-xs">
                <thead>
                  <tr className="border-b border-[var(--border-hairline)] text-[var(--text-muted)]">
                    <th className="px-4 py-2 text-left font-medium">Category</th>
                    <th className="px-4 py-2 text-left font-medium">Setting</th>
                    <th className="px-4 py-2 text-left font-medium">{compared[0].name}</th>
                    <th className="px-4 py-2 text-left font-medium">{compared[1].name}</th>
                  </tr>
                </thead>
                <tbody className="font-mono">
                  {diffItems.map((d, i) => (
                    <tr key={i} className="border-b border-[var(--border-hairline)]/50">
                      <td className="px-4 py-2 font-sans text-[var(--text-muted)]">{d.category}</td>
                      <td className="px-4 py-2 font-sans font-medium text-[var(--text-primary)]">{d.field}</td>
                      <td className="px-4 py-2 text-[var(--text-secondary)] max-w-[260px] truncate">{d.left}</td>
                      <td className="px-4 py-2 text-[var(--accent)] max-w-[260px] truncate">{d.right}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>
        </div>
      )}

      {/* Experiments table */}
      {experiments.length === 0 ? (
        <div className="rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-10 text-center space-y-3">
          <h2 className="text-base font-semibold text-[var(--text-primary)]">
            No saved experiments yet
          </h2>
          <p className="text-xs text-[var(--text-muted)] max-w-md mx-auto">
            Train a model in the Playground and click Save Run to capture its exact architecture, dataset seed, hyperparameters, metrics history, and weights.
          </p>
          <Button variant="primary" size="sm" onClick={handleSave}>
            Save Current Workspace Run
          </Button>
        </div>
      ) : (
        <div className="rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-surface)] overflow-hidden">
          <div className="px-4 py-2.5 border-b border-[var(--border-hairline)] flex items-center justify-between text-xs">
            <span className="font-medium text-[var(--text-primary)]">
              Saved Runs ({experiments.length})
            </span>
            <span className="text-[var(--text-muted)]">
              Select 2–4 runs to compare curves and config diffs
            </span>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead>
                <tr className="border-b border-[var(--border-hairline)] text-[var(--text-muted)]">
                  <th className="px-3 py-2 text-left font-medium w-8">Cmp</th>
                  <th className="px-3 py-2 text-left font-medium">Name</th>
                  <th className="px-3 py-2 text-left font-medium">Dataset</th>
                  <th className="px-3 py-2 text-left font-medium">Optimizer</th>
                  <th className="px-3 py-2 text-right font-medium">Epochs</th>
                  <th className="px-3 py-2 text-right font-medium">Val Loss</th>
                  <th className="px-3 py-2 text-right font-medium">Val Metric</th>
                  <th className="px-3 py-2 text-right font-medium">Actions</th>
                </tr>
              </thead>
              <tbody>
                {experiments.map((exp) => {
                  const isSel = selectedIds.includes(exp.id);
                  return (
                    <tr
                      key={exp.id}
                      className={`border-b border-[var(--border-hairline)]/50 hover:bg-[var(--bg-hover)] ${
                        isSel ? 'bg-[var(--accent-soft)]/50' : ''
                      }`}
                    >
                      <td className="px-3 py-2.5">
                        <input
                          type="checkbox"
                          checked={isSel}
                          onChange={() => toggleSelect(exp.id)}
                          aria-label={`Compare ${exp.name}`}
                          className="accent-[var(--accent)] cursor-pointer"
                        />
                      </td>
                      <td className="px-3 py-2.5">
                        <div className="font-medium text-[var(--text-primary)]">{exp.name}</div>
                        <div className="text-[11px] text-[var(--text-muted)]">
                          {exp.graph.name} · seed {exp.trainingConfig.seed}
                        </div>
                      </td>
                      <td className="px-3 py-2.5 text-[var(--text-secondary)]">
                        {exp.datasetConfig.name}
                      </td>
                      <td className="px-3 py-2.5 font-mono text-[var(--text-secondary)]">
                        {exp.trainingConfig.optimizer} ({exp.trainingConfig.learningRate})
                      </td>
                      <td className="px-3 py-2.5 text-right font-mono tabular-nums">
                        {exp.finalMetrics?.epoch ?? exp.history.length}
                      </td>
                      <td className="px-3 py-2.5 text-right font-mono tabular-nums">
                        {exp.finalMetrics ? exp.finalMetrics.valLoss.toFixed(4) : '—'}
                      </td>
                      <td className="px-3 py-2.5 text-right font-mono tabular-nums text-[var(--accent)]">
                        {exp.finalMetrics ? `${(exp.finalMetrics.valAcc * 100).toFixed(1)}%` : '—'}
                      </td>
                      <td className="px-3 py-2.5">
                        <div className="flex items-center justify-end gap-1">
                          <Button variant="tertiary" size="sm" onClick={() => onLoadExperiment(exp)} title="Load into Playground">
                            <Play className="h-3.5 w-3.5" />
                          </Button>
                          <Button variant="tertiary" size="sm" onClick={() => onBranchExperiment(exp)} title="Branch experiment">
                            <GitBranch className="h-3.5 w-3.5" />
                          </Button>
                          <Button variant="tertiary" size="sm" onClick={() => onDuplicateExperiment(exp)} title="Duplicate">
                            <Copy className="h-3.5 w-3.5" />
                          </Button>
                          <Button variant="tertiary" size="sm" onClick={() => handleDownloadExp(exp)} title="Export JSON">
                            <Download className="h-3.5 w-3.5" />
                          </Button>
                          <Button
                            variant="tertiary"
                            size="sm"
                            onClick={() => onDeleteExperiment(exp.id)}
                            aria-label={`Delete ${exp.name}`}
                            className="text-red-600"
                          >
                            <Trash2 className="h-3.5 w-3.5" />
                          </Button>
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </main>
  );
}
