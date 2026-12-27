import React, { useMemo } from 'react';
import {
  Bookmark,
  CheckCircle2,
  Pause,
  Play,
  RotateCcw,
  Square,
  StepForward,
  Trash2,
  XCircle,
} from 'lucide-react';
import type {
  EpochMetrics,
  GradientCheckReport,
  TrainingCheckpoint,
  TrainingConfig,
  TrainingStatus,
} from '../domain/types';
import { LOSS_LIST } from '../engine/losses';
import { OPTIMIZER_META } from '../engine/optimizers';
import { MetricsChart } from '../visualizations/MetricsChart';
import { Button } from '../components/ui/Button';
import {
  SelectField,
  SliderField,
  SwitchField,
} from '../components/ui/ControlField';

interface TrainingWorkspaceProps {
  task: 'binary' | 'multiclass' | 'regression';
  status: TrainingStatus;
  statusMessage: string | null;
  epoch: number;
  metrics: EpochMetrics | null;
  history: EpochMetrics[];
  trainingConfig: TrainingConfig;
  elapsedTotalMs: number;
  checkpoints: TrainingCheckpoint[];
  gradientReport: GradientCheckReport | null;
  isCheckingGradients: boolean;
  theme: 'light' | 'dark';
  onTrainingChange: (patch: Partial<TrainingConfig>) => void;
  onStart: () => void;
  onPause: () => void;
  onStop: () => void;
  onStep: () => void;
  onReset: () => void;
  onSaveCheckpoint: () => void;
  onRestoreCheckpoint: (cp: TrainingCheckpoint) => void;
  onDeleteCheckpoint: (id: string) => void;
  onRunGradCheck: () => void;
}

export function TrainingWorkspace({
  task,
  status,
  statusMessage,
  epoch,
  metrics,
  history,
  trainingConfig,
  elapsedTotalMs,
  checkpoints,
  gradientReport,
  isCheckingGradients,
  theme,
  onTrainingChange,
  onStart,
  onPause,
  onStop,
  onStep,
  onReset,
  onSaveCheckpoint,
  onRestoreCheckpoint,
  onDeleteCheckpoint,
  onRunGradCheck,
}: TrainingWorkspaceProps) {
  const progressPct = Math.min(100, (epoch / Math.max(1, trainingConfig.epochs)) * 100);
  const metricLabel = task === 'regression' ? 'R² Score' : 'Accuracy';

  const lossSeries = useMemo(
    () => [
      { id: 'tl', label: 'Train Loss', color: theme === 'dark' ? '#60A5FA' : '#2563EB', values: history.map((m) => ({ x: m.epoch, y: m.trainLoss })) },
      { id: 'vl', label: 'Val Loss', color: theme === 'dark' ? '#F59E0B' : '#D97706', dashed: true, values: history.map((m) => ({ x: m.epoch, y: m.valLoss })) },
    ],
    [history, theme]
  );

  const accSeries = useMemo(
    () => [
      { id: 'ta', label: `Train ${metricLabel}`, color: theme === 'dark' ? '#34D399' : '#059669', values: history.map((m) => ({ x: m.epoch, y: m.trainAcc })) },
      { id: 'va', label: `Val ${metricLabel}`, color: theme === 'dark' ? '#94A3B8' : '#64748B', dashed: true, values: history.map((m) => ({ x: m.epoch, y: m.valAcc })) },
    ],
    [history, metricLabel, theme]
  );

  const lrSeries = useMemo(
    () => [
      { id: 'lr', label: 'Learning Rate', color: theme === 'dark' ? '#A78BFA' : '#7C3AED', values: history.map((m) => ({ x: m.epoch, y: m.learningRate })) },
    ],
    [history, theme]
  );

  const gradSeries = useMemo(
    () => [
      { id: 'gn', label: 'Grad L2 Norm', color: theme === 'dark' ? '#F87171' : '#DC2626', values: history.map((m) => ({ x: m.epoch, y: m.gradNorm })) },
    ],
    [history, theme]
  );

  return (
    <main className="flex-1 overflow-y-auto p-4 lg:p-6 max-w-[1360px] w-full mx-auto space-y-6">
      {/* Header & Transport Controls */}
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-[var(--border-hairline)] pb-4">
        <div>
          <h1 className="text-xl font-semibold tracking-tight text-[var(--text-primary)]">
            Training Dashboard
          </h1>
          <p className="text-xs text-[var(--text-muted)] mt-1">
            Asynchronous Web Worker execution · {OPTIMIZER_META[trainingConfig.optimizer].label} · {trainingConfig.loss}
            {statusMessage ? ` · ${statusMessage}` : ''}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {status === 'running' ? (
            <Button variant="primary" size="sm" onClick={onPause}>
              <Pause className="h-3.5 w-3.5" />
              Pause
            </Button>
          ) : (
            <Button variant="primary" size="sm" onClick={onStart}>
              <Play className="h-3.5 w-3.5" />
              {epoch > 0 ? 'Resume' : 'Start Training'}
            </Button>
          )}
          <Button variant="secondary" size="sm" onClick={onStep}>
            <StepForward className="h-3.5 w-3.5" />
            Step
          </Button>
          <Button variant="secondary" size="sm" onClick={onStop} disabled={status === 'idle'}>
            <Square className="h-3.5 w-3.5" />
            Stop
          </Button>
          <Button variant="secondary" size="sm" onClick={onReset}>
            <RotateCcw className="h-3.5 w-3.5" />
            Reset
          </Button>
          <Button variant="secondary" size="sm" onClick={onSaveCheckpoint}>
            <Bookmark className="h-3.5 w-3.5" />
            Save Checkpoint
          </Button>
        </div>
      </div>

      {/* Progress & Key Metrics Strip */}
      <div className="space-y-2.5">
        <div className="grid grid-cols-2 sm:grid-cols-5 gap-4">
          <div>
            <div className="text-[11px] text-[var(--text-muted)]">Epoch</div>
            <div className="font-mono text-2xl font-semibold tabular-nums">
              {epoch}
              <span className="text-xs font-normal text-[var(--text-muted)]"> / {trainingConfig.epochs}</span>
            </div>
          </div>
          <div>
            <div className="text-[11px] text-[var(--text-muted)]">Train Loss</div>
            <div className="font-mono text-2xl font-semibold tabular-nums">
              {metrics ? metrics.trainLoss.toFixed(4) : '—'}
            </div>
          </div>
          <div>
            <div className="text-[11px] text-[var(--text-muted)]">Val Loss</div>
            <div className="font-mono text-2xl font-semibold tabular-nums">
              {metrics ? metrics.valLoss.toFixed(4) : '—'}
            </div>
          </div>
          <div>
            <div className="text-[11px] text-[var(--text-muted)]">Val {metricLabel}</div>
            <div className="font-mono text-2xl font-semibold tabular-nums text-[var(--accent)]">
              {metrics ? `${(metrics.valAcc * 100).toFixed(1)}%` : '—'}
            </div>
          </div>
          <div>
            <div className="text-[11px] text-[var(--text-muted)]">Elapsed Time</div>
            <div className="font-mono text-2xl font-semibold tabular-nums">
              {(elapsedTotalMs / 1000).toFixed(2)}
              <span className="text-xs font-normal text-[var(--text-muted)]"> s</span>
            </div>
          </div>
        </div>
        <div className="h-1.5 w-full rounded-full bg-[var(--bg-subtle)] overflow-hidden">
          <div
            className="h-full bg-[var(--accent)] transition-all duration-150"
            style={{ width: `${progressPct}%` }}
          />
        </div>
      </div>

      {/* Live Charts Grid */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        <MetricsChart title="Loss Curves" series={lossSeries} formatY={(v) => v.toFixed(3)} height={200} />
        <MetricsChart title={`${metricLabel} Curves`} series={accSeries} formatY={(v) => `${(v * 100).toFixed(1)}%`} yMaxClamp={1} height={200} />
        <MetricsChart title="Learning Rate Schedule" series={lrSeries} formatY={(v) => v.toExponential(1)} height={160} />
        <MetricsChart title="Gradient Global L2 Norm" series={gradSeries} formatY={(v) => v.toFixed(3)} height={160} />
      </div>

      {/* Hyperparameters + Checkpoints */}
      <div className="grid grid-cols-1 lg:grid-cols-[1fr_360px] gap-5">
        <div className="rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-4 grid grid-cols-1 sm:grid-cols-2 gap-4">
          <SelectField
            label="Optimizer"
            value={trainingConfig.optimizer}
            options={[
              { value: 'adam', label: 'Adam' },
              { value: 'sgd', label: 'SGD' },
              { value: 'momentum', label: 'Momentum' },
              { value: 'rmsprop', label: 'RMSProp' },
            ]}
            onChange={(v) => onTrainingChange({ optimizer: v })}
          />
          <SelectField
            label="Loss Function"
            value={trainingConfig.loss}
            options={LOSS_LIST.map((l) => ({ value: l.id, label: l.label }))}
            onChange={(v) => onTrainingChange({ loss: v })}
          />
          <SliderField
            label="Base Learning Rate"
            value={trainingConfig.learningRate}
            min={0.001}
            max={0.2}
            step={0.001}
            formatValue={(v) => v.toFixed(3)}
            onChange={(v) => onTrainingChange({ learningRate: v })}
          />
          <SliderField
            label="Batch Size"
            value={trainingConfig.batchSize}
            min={4}
            max={64}
            step={4}
            onChange={(v) => onTrainingChange({ batchSize: v })}
          />
          <SliderField
            label="Max Epochs"
            value={trainingConfig.epochs}
            min={20}
            max={500}
            step={10}
            onChange={(v) => onTrainingChange({ epochs: v })}
          />
          <SliderField
            label="Gradient Clip Norm"
            value={trainingConfig.gradientClipNorm}
            min={0}
            max={15}
            step={0.5}
            formatValue={(v) => (v === 0 ? 'Off' : v.toFixed(1))}
            onChange={(v) => onTrainingChange({ gradientClipNorm: v })}
          />
          <SelectField
            label="LR Schedule"
            value={trainingConfig.lrSchedule}
            options={[
              { value: 'constant', label: 'Constant' },
              { value: 'cosine', label: 'Cosine Annealing' },
              { value: 'exponential', label: 'Exponential Decay' },
              { value: 'step', label: 'Step Decay' },
            ]}
            onChange={(v) => onTrainingChange({ lrSchedule: v })}
          />
          <SelectField
            label="Regularization"
            value={trainingConfig.regularization}
            options={[
              { value: 'none', label: 'None' },
              { value: 'l2', label: 'L2 Weight Decay' },
              { value: 'l1', label: 'L1 Sparsity' },
            ]}
            onChange={(v) => onTrainingChange({ regularization: v })}
          />
          <SwitchField
            label="Early Stopping"
            checked={trainingConfig.earlyStoppingEnabled}
            onChange={(v) => onTrainingChange({ earlyStoppingEnabled: v })}
            description={`Patience ${trainingConfig.earlyStoppingPatience} epochs`}
          />
          <SwitchField
            label="Shuffle Each Epoch"
            checked={trainingConfig.shuffleEachEpoch}
            onChange={(v) => onTrainingChange({ shuffleEachEpoch: v })}
          />
        </div>

        {/* Checkpoints */}
        <div className="rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-4 space-y-3">
          <div className="flex items-center justify-between">
            <h2 className="text-[13px] font-semibold text-[var(--text-primary)]">Checkpoints</h2>
            <span className="font-mono text-[11px] text-[var(--text-muted)]">{checkpoints.length} saved</span>
          </div>
          {checkpoints.length === 0 ? (
            <p className="text-xs text-[var(--text-muted)] py-4">
              Save a checkpoint during or after training to snapshot exact weights and restore later.
            </p>
          ) : (
            <div className="space-y-2 max-h-[260px] overflow-y-auto">
              {checkpoints.map((cp) => (
                <div
                  key={cp.id}
                  className="interactive-card flex items-center justify-between gap-2 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-3 py-2 text-xs"
                >
                  <div className="min-w-0">
                    <div className="font-medium text-[var(--text-primary)] truncate">{cp.label}</div>
                    <div className="font-mono text-[10.5px] tabular-nums text-[var(--text-muted)]">
                      ep {cp.epoch} · loss {cp.metrics.valLoss.toFixed(3)} · {(cp.metrics.valAcc * 100).toFixed(1)}%
                    </div>
                  </div>
                  <div className="flex items-center gap-1 shrink-0">
                    <Button variant="tertiary" size="sm" onClick={() => onRestoreCheckpoint(cp)}>
                      Restore
                    </Button>
                    <Button
                      variant="icon"
                      size="icon"
                      className="h-7 w-7"
                      aria-label={`Delete ${cp.label}`}
                      onClick={() => onDeleteCheckpoint(cp.id)}
                    >
                      <Trash2 className="h-3.5 w-3.5 text-[var(--text-muted)]" />
                    </Button>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>

      {/* Finite-Difference Gradient Checker */}
      <div className="rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-4 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-[13px] font-semibold text-[var(--text-primary)]">
              Finite-Difference Gradient Verification
            </h2>
            <p className="text-xs text-[var(--text-muted)]">
              Compares analytical backpropagation against central differences (L(θ+ε) − L(θ−ε)) / 2ε.
            </p>
          </div>
          <Button variant="secondary" size="sm" onClick={onRunGradCheck} disabled={isCheckingGradients}>
            {isCheckingGradients ? 'Running check...' : 'Run Gradient Check'}
          </Button>
        </div>

        {gradientReport && (
          <div className="space-y-3 pt-1">
            <div className="flex flex-wrap items-center gap-4 text-xs">
              <span
                className={`inline-flex items-center gap-1.5 font-medium ${
                  gradientReport.allPassed ? 'text-emerald-600 dark:text-emerald-400' : 'text-amber-600 dark:text-amber-400'
                }`}
              >
                {gradientReport.allPassed ? (
                  <CheckCircle2 className="h-4 w-4" />
                ) : (
                  <XCircle className="h-4 w-4" />
                )}
                {gradientReport.passedCount} / {gradientReport.totalChecked} parameters passed
              </span>
              <span className="font-mono tabular-nums text-[var(--text-muted)]">
                max rel err {gradientReport.maxRelError.toExponential(2)} · tol {gradientReport.tolerance.toExponential(1)}
              </span>
            </div>

            <div className="overflow-x-auto max-h-[240px]">
              <table className="w-full text-xs">
                <thead>
                  <tr className="border-b border-[var(--border-hairline)] text-[var(--text-muted)]">
                    <th className="py-1.5 text-left font-medium">Layer</th>
                    <th className="py-1.5 text-left font-medium">Param</th>
                    <th className="py-1.5 text-right font-medium">Analytic</th>
                    <th className="py-1.5 text-right font-medium">Numeric</th>
                    <th className="py-1.5 text-right font-medium">Rel Error</th>
                    <th className="py-1.5 text-right font-medium">Status</th>
                  </tr>
                </thead>
                <tbody className="font-mono tabular-nums">
                  {gradientReport.entries.slice(0, 20).map((e, i) => (
                    <tr key={i} className="border-b border-[var(--border-hairline)]/50">
                      <td className="py-1.5 font-sans text-[var(--text-primary)]">{e.layerName}</td>
                      <td className="py-1.5 text-[var(--text-muted)]">{e.paramName}{e.index}</td>
                      <td className="py-1.5 text-right">{e.analytic.toExponential(3)}</td>
                      <td className="py-1.5 text-right">{e.numeric.toExponential(3)}</td>
                      <td className="py-1.5 text-right">{e.relError.toExponential(2)}</td>
                      <td className={`py-1.5 text-right font-sans ${e.passed ? 'text-emerald-600 dark:text-emerald-400' : 'text-amber-600'}`}>
                        {e.passed ? 'Pass' : 'Kink/Warn'}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </div>
    </main>
  );
}
