import React, { useState } from 'react';
import { motion } from 'framer-motion';
import { ArrowRight, BarChart3 } from 'lucide-react';
import type {
  DatasetSplit,
  EvaluationResult,
  LayerInspectionData,
  ModelSummary,
} from '../domain/types';
import { formatShape } from '../engine/tensor';
import { HistogramChart, WeightHeatmap } from '../visualizations/HeatmapMatrix';
import { ConfusionMatrix } from '../visualizations/ConfusionMatrix';
import { SpatialFilterView } from '../visualizations/SpatialFilterView';
import { SegmentedControl } from '../components/ui/SegmentedControl';
import { Button } from '../components/ui/Button';
import { Skeleton } from '../components/ui/Skeleton';

interface WeightsWorkspaceProps {
  dataset: DatasetSplit;
  summary: ModelSummary;
  layers: LayerInspectionData[];
  evaluation: EvaluationResult | null;
  theme: 'light' | 'dark';
  onEvaluateSplit: (split: 'train' | 'val' | 'test') => void;
}

export function WeightsWorkspace({
  dataset,
  summary,
  layers,
  evaluation,
  theme,
  onEvaluateSplit,
}: WeightsWorkspaceProps) {
  const [section, setSection] = useState<'weights' | 'evaluation' | 'predictions'>('weights');
  const [evalSplit, setEvalSplit] = useState<'train' | 'val' | 'test'>('test');
  const [switchingSplit, setSwitchingSplit] = useState(false);

  const weightedLayers = layers.filter((l) => l.weights && l.weights.length > 0);
  const allWeights = weightedLayers.flatMap((l) => (l.weights ?? []).flat());
  const allGrads = weightedLayers.flatMap((l) => (l.gradients ?? []).flat());

  const handleSplitChange = (sp: 'train' | 'val' | 'test') => {
    setEvalSplit(sp);
    setSwitchingSplit(true);
    onEvaluateSplit(sp);
    window.setTimeout(() => setSwitchingSplit(false), 160);
  };

  return (
    <main className="flex-1 overflow-y-auto p-4 lg:p-6 max-w-[1360px] w-full mx-auto space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-[var(--border-hairline)] pb-4">
        <div>
          <h1 className="text-xl font-semibold tracking-tight text-[var(--text-primary)]">
            Weights, Activations & Evaluation
          </h1>
          <p className="text-xs text-[var(--text-muted)] mt-1">
            Parameter heatmaps, gradient distributions, interactive confusion matrices, and per-sample prediction audits.
          </p>
        </div>

        <div data-tour="weights-tabs">
          <SegmentedControl
            layoutId="weights-section-tab"
            value={section}
            onChange={setSection}
            ariaLabel="Inspection view"
            options={[
              { value: 'weights', label: 'Weights & Gradients' },
              { value: 'evaluation', label: 'Confusion Matrix & Eval' },
              { value: 'predictions', label: 'Predictions' },
            ]}
          />
        </div>
      </div>

      {section === 'weights' && (
        <motion.div
          key="weights-tab"
          initial={{ opacity: 0, y: 6 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.24, ease: [0.22, 1, 0.36, 1] }}
          className="space-y-5"
        >
          {/* Quick link strip to Confusion Matrix for classification tasks */}
          {evaluation?.confusion && (
            <div className="interactive-card flex flex-wrap items-center justify-between gap-3 rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-4 py-3">
              <div className="flex items-center gap-3 text-xs">
                <BarChart3 className="h-4 w-4 text-[var(--accent)] shrink-0" />
                <span className="text-[var(--text-primary)] font-medium">
                  Classification Confusion Matrix ready
                </span>
                <span className="font-mono tabular-nums text-[var(--text-muted)]">
                  Macro F1 {(evaluation.confusion.macroF1 * 100).toFixed(1)}% · n={evaluation.sampleCount} ({evaluation.split})
                </span>
              </div>
              <Button variant="secondary" size="sm" onClick={() => setSection('evaluation')}>
                Open Confusion Matrix
                <ArrowRight className="h-3.5 w-3.5" />
              </Button>
            </div>
          )}

          {/* Distribution overview */}
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <div className="interactive-card rounded-xl">
              <HistogramChart
                values={allWeights}
                title="All Weights Distribution"
                color={theme === 'dark' ? '#60A5FA' : '#2563EB'}
              />
            </div>
            <div className="interactive-card rounded-xl">
              <HistogramChart
                values={allGrads}
                title="All Gradients Distribution (∂L/∂W)"
                color={theme === 'dark' ? '#F59E0B' : '#D97706'}
              />
            </div>
          </div>

          {summary.isSpatial && <SpatialFilterView dataset={dataset} layers={layers} />}

          {/* Per-layer weight matrices */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            {weightedLayers.map((layer) => (
              <div key={layer.id} className="space-y-2 interactive-card rounded-xl">
                <WeightHeatmap
                  matrix={layer.weights!}
                  title={`${layer.name} (${layer.type})`}
                  subtitle={`shape ${formatShape(layer.weightShape)} · μ=${(layer.weightMean ?? 0).toFixed(2)} σ=${(layer.weightStd ?? 0).toFixed(2)}`}
                  theme={theme}
                />
                {layer.gradMeanAbs !== undefined && (
                  <div className="flex justify-between px-1 pb-1 font-mono text-[11px] tabular-nums text-[var(--text-muted)]">
                    <span>mean |∇| = {layer.gradMeanAbs.toExponential(2)}</span>
                    <span>max |∇| = {(layer.gradMaxAbs ?? 0).toExponential(2)}</span>
                    {layer.deadNeuronRatio !== undefined && (
                      <span>zero act = {(layer.deadNeuronRatio * 100).toFixed(0)}%</span>
                    )}
                  </div>
                )}
              </div>
            ))}
          </div>
          {weightedLayers.length === 0 && (
            <p className="text-sm text-[var(--text-muted)]">No trainable weight layers present in this model.</p>
          )}

          {/* Layer activations summary */}
          <div className="panel-surface rounded-xl overflow-hidden">
            <div className="px-4 py-2.5 border-b border-[var(--border-hairline)] text-[13px] font-medium">
              Layer Summary & Complexity
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-xs">
                <thead>
                  <tr className="border-b border-[var(--border-hairline)] text-[var(--text-muted)]">
                    <th className="px-4 py-2 text-left font-medium">Layer</th>
                    <th className="px-4 py-2 text-left font-medium">Type</th>
                    <th className="px-4 py-2 text-right font-medium">Input</th>
                    <th className="px-4 py-2 text-right font-medium">Output</th>
                    <th className="px-4 py-2 text-right font-medium">Weight σ</th>
                    <th className="px-4 py-2 text-right font-medium">Mean |∇|</th>
                  </tr>
                </thead>
                <tbody className="font-mono tabular-nums">
                  {layers.map((l) => (
                    <tr key={l.id} className="interactive-row border-b border-[var(--border-hairline)]/50">
                      <td className="px-4 py-2 font-sans text-[var(--text-primary)]">{l.name}</td>
                      <td className="px-4 py-2 text-[var(--text-muted)]">{l.type}</td>
                      <td className="px-4 py-2 text-right">{formatShape(l.inputShape)}</td>
                      <td className="px-4 py-2 text-right">{formatShape(l.outputShape)}</td>
                      <td className="px-4 py-2 text-right">{l.weightStd !== undefined ? l.weightStd.toFixed(3) : '—'}</td>
                      <td className="px-4 py-2 text-right">{l.gradMeanAbs !== undefined ? l.gradMeanAbs.toExponential(2) : '—'}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </motion.div>
      )}

      {section === 'evaluation' && (
        <motion.div
          key="eval-tab"
          initial={{ opacity: 0, y: 6 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.24, ease: [0.22, 1, 0.36, 1] }}
          className="space-y-5"
        >
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-3">
              <span className="text-xs text-[var(--text-secondary)]">Evaluate on split:</span>
              <SegmentedControl
                layoutId="eval-split-tab"
                value={evalSplit}
                onChange={handleSplitChange}
                ariaLabel="Evaluation split"
                options={[
                  { value: 'train', label: `Train (${dataset.stats.trainCount})` },
                  { value: 'val', label: `Val (${dataset.stats.valCount})` },
                  { value: 'test', label: `Test (${dataset.stats.testCount})` },
                ]}
              />
            </div>
          </div>

          {!evaluation || switchingSplit ? (
            <div className="grid grid-cols-1 lg:grid-cols-[1fr_340px] gap-5">
              <div className="rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-5 space-y-4">
                <Skeleton className="h-5 w-56" />
                <Skeleton className="h-44 w-full rounded-xl" />
                <Skeleton className="h-24 w-full rounded-xl" />
              </div>
              <div className="rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-5 space-y-3">
                <Skeleton className="h-5 w-40" />
                <Skeleton className="h-4 w-full" />
                <Skeleton className="h-4 w-full" />
                <Skeleton className="h-16 w-full mt-2" />
              </div>
            </div>
          ) : (
            <div className="grid grid-cols-1 lg:grid-cols-[1fr_340px] gap-5 items-start">
              <div className="panel-surface rounded-xl p-5 space-y-4">
                <div className="flex items-baseline justify-between gap-2">
                  <h2 className="text-sm font-semibold text-[var(--text-primary)]">
                    {evaluation.task === 'regression'
                      ? 'Regression Error Metrics'
                      : 'Confusion Matrix & Per-Class Error Analysis'}
                  </h2>
                  <span className="font-mono text-xs tabular-nums text-[var(--text-muted)]">
                    loss {evaluation.loss.toFixed(4)} · n={evaluation.sampleCount}
                  </span>
                </div>

                {evaluation.confusion && (
                  <ConfusionMatrix confusion={evaluation.confusion} theme={theme} />
                )}

                {evaluation.regression && (
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 pt-2">
                    <div className="interactive-card rounded-lg border border-[var(--border-hairline)] p-3">
                      <div className="text-xs text-[var(--text-muted)]">MSE</div>
                      <div className="font-mono text-2xl font-semibold tabular-nums mt-0.5">
                        {evaluation.regression.mse.toFixed(4)}
                      </div>
                    </div>
                    <div className="interactive-card rounded-lg border border-[var(--border-hairline)] p-3">
                      <div className="text-xs text-[var(--text-muted)]">RMSE</div>
                      <div className="font-mono text-2xl font-semibold tabular-nums mt-0.5">
                        {evaluation.regression.rmse.toFixed(4)}
                      </div>
                    </div>
                    <div className="interactive-card rounded-lg border border-[var(--border-hairline)] p-3">
                      <div className="text-xs text-[var(--text-muted)]">MAE</div>
                      <div className="font-mono text-2xl font-semibold tabular-nums mt-0.5">
                        {evaluation.regression.mae.toFixed(4)}
                      </div>
                    </div>
                    <div className="interactive-card rounded-lg border border-[var(--border-hairline)] p-3">
                      <div className="text-xs text-[var(--text-muted)]">R² Score</div>
                      <div className="font-mono text-2xl font-semibold tabular-nums text-[var(--accent)] mt-0.5">
                        {evaluation.regression.r2.toFixed(3)}
                      </div>
                    </div>
                  </div>
                )}
              </div>

              <div className="panel-surface interactive-card rounded-xl p-5 space-y-4">
                <h2 className="text-sm font-semibold text-[var(--text-primary)]">
                  Train vs Validation Fit
                </h2>
                <dl className="space-y-2.5 text-xs">
                  <div className="flex justify-between">
                    <dt className="text-[var(--text-muted)]">Train Loss</dt>
                    <dd className="font-mono tabular-nums">{evaluation.trainVsValGap.trainLoss.toFixed(4)}</dd>
                  </div>
                  <div className="flex justify-between">
                    <dt className="text-[var(--text-muted)]">Validation Loss</dt>
                    <dd className="font-mono tabular-nums">{evaluation.trainVsValGap.valLoss.toFixed(4)}</dd>
                  </div>
                  <div className="flex justify-between">
                    <dt className="text-[var(--text-muted)]">Train Metric</dt>
                    <dd className="font-mono tabular-nums">{(evaluation.trainVsValGap.trainMetric * 100).toFixed(1)}%</dd>
                  </div>
                  <div className="flex justify-between">
                    <dt className="text-[var(--text-muted)]">Validation Metric</dt>
                    <dd className="font-mono tabular-nums">{(evaluation.trainVsValGap.valMetric * 100).toFixed(1)}%</dd>
                  </div>
                </dl>
                <div className="border-t border-[var(--border-hairline)] pt-3 space-y-1">
                  <div className="text-xs font-medium capitalize text-[var(--text-primary)]">
                    Diagnosis: {evaluation.trainVsValGap.diagnosis.replace(/_/g, ' ')}
                  </div>
                  <p className="text-xs text-[var(--text-muted)] leading-relaxed">
                    {evaluation.trainVsValGap.summary}
                  </p>
                </div>
              </div>
            </div>
          )}
        </motion.div>
      )}

      {section === 'predictions' && (
        <motion.div
          key="predictions-tab"
          initial={{ opacity: 0, y: 6 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.24, ease: [0.22, 1, 0.36, 1] }}
          className="panel-surface rounded-xl overflow-hidden"
        >
          <div className="px-4 py-3 border-b border-[var(--border-hairline)] flex items-center justify-between">
            <span className="text-[13px] font-medium">
              Sample Predictions ({evaluation?.predictions.length ?? 0})
            </span>
            <span className="text-xs text-[var(--text-muted)] capitalize">
              Split: {evaluation?.split ?? evalSplit}
            </span>
          </div>
          <div className="overflow-x-auto max-h-[480px]">
            <table className="w-full text-xs">
              <thead>
                <tr className="border-b border-[var(--border-hairline)] text-[var(--text-muted)]">
                  <th className="px-4 py-2 text-left font-medium">#</th>
                  <th className="px-4 py-2 text-right font-medium">Input</th>
                  <th className="px-4 py-2 text-right font-medium">Actual</th>
                  <th className="px-4 py-2 text-right font-medium">Predicted</th>
                  <th className="px-4 py-2 text-right font-medium">Error</th>
                  <th className="px-4 py-2 text-right font-medium">Result</th>
                </tr>
              </thead>
              <tbody className="font-mono tabular-nums">
                {(evaluation?.predictions ?? []).slice(0, 60).map((p) => (
                  <tr key={p.index} className="interactive-row border-b border-[var(--border-hairline)]/50">
                    <td className="px-4 py-1.5 text-[var(--text-muted)]">{p.index}</td>
                    <td className="px-4 py-1.5 text-right text-[var(--text-secondary)]">
                      ({p.rawX.slice(0, 2).map((v) => v.toFixed(2)).join(', ')})
                    </td>
                    <td className="px-4 py-1.5 text-right">
                      {evaluation?.task === 'regression' ? p.actual.toFixed(3) : p.actual}
                    </td>
                    <td className="px-4 py-1.5 text-right">
                      {evaluation?.task === 'regression'
                        ? p.predicted.toFixed(3)
                        : `${p.predicted}${p.probabilities ? ` (${(Math.max(...p.probabilities) * 100).toFixed(0)}%)` : ''}`}
                    </td>
                    <td className="px-4 py-1.5 text-right">{p.error.toFixed(3)}</td>
                    <td className={`px-4 py-1.5 text-right font-sans ${p.correct ? 'text-emerald-600 dark:text-emerald-400' : 'text-amber-600 dark:text-amber-400'}`}>
                      {p.correct ? 'Match' : 'Miss'}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </motion.div>
      )}
    </main>
  );
}
