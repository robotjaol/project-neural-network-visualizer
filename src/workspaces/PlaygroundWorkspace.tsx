import React, { useMemo, useState } from 'react';
import { toast } from 'sonner';
import {
  Activity,
  ChevronLeft,
  ChevronRight,
  Database,
  Download,
  Layers,
  Minus,
  Plus,
  SlidersHorizontal,
  Sparkles,
} from 'lucide-react';
import type {
  BoundaryGridPayload,
  ComputationalGraph,
  DatasetConfig,
  DatasetPresetId,
  DatasetSplit,
  EpochMetrics,
  EvaluationResult,
  FeatureTransformId,
  LayerInspectionData,
  ModelSummary,
  ReplayFrame,
  SelectionTarget,
  SidebarTabId,
  TrainingConfig,
  TrainingStatus,
} from '../domain/types';
import {
  DATASET_PRESET_META,
  FEATURE_TRANSFORM_META,
} from '../domain/config';
import { OPTIMIZER_META } from '../engine/optimizers';
import { ARCHITECTURE_PRESETS } from '../engine/sampleArchitectures';
import { estimateTrainingSchedule, formatDurationEstimate } from '../engine/trainingPlanner';
import { formatShape } from '../engine/tensor';
import { DecisionBoundaryCanvas } from '../visualizations/DecisionBoundaryCanvas';
import { NetworkDiagram } from '../visualizations/NetworkDiagram';
import { downloadDiagramPng } from '../visualizations/exportDiagramPng';
import { MetricsChart } from '../visualizations/MetricsChart';
import { SpatialFilterView } from '../visualizations/SpatialFilterView';
import { Button } from '../components/ui/Button';
import { LoadingSpinner } from '../components/ui/Skeleton';
import { CollapsibleSection } from '../components/ui/CollapsibleSection';
import { SegmentedControl } from '../components/ui/SegmentedControl';
import {
  SelectField,
  SliderField,
  SwitchField,
} from '../components/ui/ControlField';

interface PlaygroundWorkspaceProps {
  graph: ComputationalGraph;
  summary: ModelSummary;
  dataset: DatasetSplit;
  datasetConfig: DatasetConfig;
  trainingConfig: TrainingConfig;
  status: TrainingStatus;
  epoch: number;
  runRemainingMs: number | null;
  targetEpochs: number | null;
  statusMessage: string | null;
  metrics: EpochMetrics | null;
  history: EpochMetrics[];
  layers: LayerInspectionData[];
  boundary: BoundaryGridPayload | null;
  evaluation: EvaluationResult | null;
  replayFrames: ReplayFrame[];
  activeReplayIndex: number | null;
  theme: 'light' | 'dark';
  selection: SelectionTarget;
  onSelect: (sel: SelectionTarget) => void;
  onDatasetChange: (patch: Partial<DatasetConfig>) => void;
  onSelectDatasetPreset: (id: DatasetPresetId) => void;
  onTrainingChange: (patch: Partial<TrainingConfig>) => void;
  onQuickModifyLayer: (layerId: string, patch: Partial<ComputationalGraph['nodes'][number]['params']>) => void;
  onAddHiddenLayer: () => void;
  onRemoveHiddenLayer: () => void;
  onSelectPresetArch: (presetId: string) => void;
  onReplayChange: (idx: number | null) => void;
  onOpenArchitecture: () => void;
  onRunGradCheck: () => void;
  isCheckingGradients: boolean;
}

export function PlaygroundWorkspace({
  graph,
  summary,
  dataset,
  datasetConfig,
  trainingConfig,
  status,
  epoch,
  runRemainingMs,
  targetEpochs,
  statusMessage,
  metrics,
  history,
  layers,
  boundary,
  evaluation,
  replayFrames,
  activeReplayIndex,
  theme,
  selection,
  onSelect,
  onDatasetChange,
  onSelectDatasetPreset,
  onTrainingChange,
  onQuickModifyLayer,
  onAddHiddenLayer,
  onRemoveHiddenLayer,
  onSelectPresetArch,
  onReplayChange,
  onOpenArchitecture,
  onRunGradCheck,
  isCheckingGradients,
}: PlaygroundWorkspaceProps) {
  const [sidebarTab, setSidebarTab] = useState<SidebarTabId>('model');
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [inspectorOpen, setInspectorOpen] = useState(true);
  const [exportingPng, setExportingPng] = useState(false);

  const handleExportTopologyPng = async () => {
    try {
      setExportingPng(true);
      const dims = await downloadDiagramPng({
        graph,
        layers,
        theme,
        mode: 'topology',
        scale: 3,
      });
      toast.success(`Saved network diagram (${dims.width}×${dims.height}px PNG)`);
    } catch (err) {
      toast.error(err instanceof Error ? err.message : 'PNG export failed');
    } finally {
      setExportingPng(false);
    }
  };
  const [showTest, setShowTest] = useState(true);
  const [showVal, setShowVal] = useState(true);
  const [showContours, setShowContours] = useState(true);

  const hiddenLayers = useMemo(
    () => graph.nodes.filter((n) => n.type === 'dense'),
    [graph.nodes]
  );

  const selectedLayer = useMemo(() => {
    const id = selection.layerId ?? selection.targetLayerId;
    return id ? layers.find((l) => l.id === id) : layers.find((l) => l.type === 'dense') ?? layers[0];
  }, [layers, selection]);

  const lossSeries = useMemo(
    () => [
      {
        id: 'train-loss',
        label: 'Train',
        color: theme === 'dark' ? '#60A5FA' : '#2563EB',
        values: history.map((m) => ({ x: m.epoch, y: m.trainLoss })),
      },
      {
        id: 'val-loss',
        label: 'Validation',
        color: theme === 'dark' ? '#F59E0B' : '#D97706',
        dashed: true,
        values: history.map((m) => ({ x: m.epoch, y: m.valLoss })),
      },
    ],
    [history, theme]
  );

  const metricLabel = graph.task === 'regression' ? 'R² Score' : 'Accuracy';
  const accSeries = useMemo(
    () => [
      {
        id: 'train-acc',
        label: 'Train',
        color: theme === 'dark' ? '#34D399' : '#059669',
        values: history.map((m) => ({ x: m.epoch, y: m.trainAcc })),
      },
      {
        id: 'val-acc',
        label: 'Validation',
        color: theme === 'dark' ? '#94A3B8' : '#64748B',
        dashed: true,
        values: history.map((m) => ({ x: m.epoch, y: m.valAcc })),
      },
    ],
    [history, theme]
  );

  const toggleFeature = (fid: FeatureTransformId) => {
    const exists = datasetConfig.features.includes(fid);
    if (exists && datasetConfig.features.length <= 1) return;
    const next = exists
      ? datasetConfig.features.filter((f) => f !== fid)
      : [...datasetConfig.features, fid];
    onDatasetChange({ features: next });
  };

  const replayFrame = activeReplayIndex !== null ? replayFrames[activeReplayIndex] : null;
  const activeMetrics = replayFrame?.metrics ?? metrics;

  return (
    <div className="flex flex-1 min-h-0 flex-col lg:flex-row">
      {/* Left collapsible control rail */}
      <aside
        data-tour="playground-sidebar"
        className={`border-b lg:border-b-0 lg:border-r border-[var(--border-hairline)] bg-[var(--bg-surface)] transition-all shrink-0 ${
          sidebarOpen ? 'lg:w-[292px]' : 'lg:w-10'
        }`}
      >
        {!sidebarOpen ? (
          <div className="flex lg:flex-col items-center justify-center p-1.5 gap-2">
            <Button
              variant="icon"
              size="icon"
              onClick={() => setSidebarOpen(true)}
              aria-label="Expand controls panel"
              title="Expand controls"
            >
              <ChevronRight className="h-4 w-4" />
            </Button>
          </div>
        ) : (
          <div className="flex h-full flex-col">
            <div className="flex items-center justify-between gap-2 px-3 py-2 border-b border-[var(--border-hairline)]">
              <SegmentedControl<SidebarTabId>
                layoutId="pg-sidebar-tab"
                value={sidebarTab}
                onChange={setSidebarTab}
                ariaLabel="Controls section"
                options={[
                  { value: 'model', label: 'Model' },
                  { value: 'data', label: 'Data' },
                  { value: 'training', label: 'Train' },
                  { value: 'diagnostics', label: 'Diag' },
                ]}
              />
              <Button
                variant="icon"
                size="icon"
                className="h-7 w-7 hidden lg:inline-flex"
                onClick={() => setSidebarOpen(false)}
                aria-label="Collapse controls panel"
                title="Collapse controls"
              >
                <ChevronLeft className="h-3.5 w-3.5" />
              </Button>
            </div>

            <div className="flex-1 overflow-y-auto px-3 py-1">
              {sidebarTab === 'model' && (
                <>
                  <CollapsibleSection
                    title="Architecture Preset"
                    icon={<Sparkles className="h-3.5 w-3.5" />}
                    defaultOpen={false}
                    meta={graph.name}
                  >
                    <div className="space-y-1.5">
                      {ARCHITECTURE_PRESETS.map((preset) => (
                        <button
                          key={preset.id}
                          type="button"
                          onClick={() => onSelectPresetArch(preset.id)}
                          className="interactive-card w-full rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 py-2 text-left cursor-pointer"
                        >
                          <div className="text-xs font-medium text-[var(--text-primary)]">
                            {preset.name}
                          </div>
                          <div className="text-[11px] text-[var(--text-muted)] line-clamp-1">
                            {preset.description}
                          </div>
                        </button>
                      ))}
                    </div>
                  </CollapsibleSection>

                  <CollapsibleSection
                    title="Hidden Layers"
                    icon={<Layers className="h-3.5 w-3.5" />}
                    meta={`${hiddenLayers.length} dense`}
                  >
                    <div className="flex items-center gap-1.5">
                      <Button
                        variant="secondary"
                        size="sm"
                        className="flex-1"
                        onClick={onAddHiddenLayer}
                        disabled={summary.isSpatial}
                      >
                        <Plus className="h-3.5 w-3.5" />
                        Add Layer
                      </Button>
                      <Button
                        variant="secondary"
                        size="sm"
                        onClick={onRemoveHiddenLayer}
                        disabled={hiddenLayers.length === 0 || summary.isSpatial}
                        aria-label="Remove last hidden layer"
                      >
                        <Minus className="h-3.5 w-3.5" />
                      </Button>
                    </div>

                    <div className="space-y-2.5 pt-1">
                      {hiddenLayers.map((node) => (
                        <div
                          key={node.id}
                          className="rounded-lg bg-[var(--bg-subtle)]/70 p-2.5 space-y-2"
                        >
                          <div className="flex items-center justify-between gap-2">
                            <span className="text-xs font-medium text-[var(--text-primary)]">
                              {node.name}
                            </span>
                            <div className="flex items-center gap-1">
                              <button
                                type="button"
                                aria-label={`Decrease units in ${node.name}`}
                                onClick={() =>
                                  onQuickModifyLayer(node.id, {
                                    units: Math.max(1, (node.params.units ?? 4) - 1),
                                  })
                                }
                                className="flex h-6 w-6 items-center justify-center rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-primary)] hover:bg-[var(--bg-hover)] cursor-pointer"
                              >
                                <Minus className="h-3 w-3" />
                              </button>
                              <span className="w-6 text-center font-mono text-xs tabular-nums">
                                {node.params.units}
                              </span>
                              <button
                                type="button"
                                aria-label={`Increase units in ${node.name}`}
                                onClick={() =>
                                  onQuickModifyLayer(node.id, {
                                    units: Math.min(32, (node.params.units ?? 4) + 1),
                                  })
                                }
                                className="flex h-6 w-6 items-center justify-center rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-primary)] hover:bg-[var(--bg-hover)] cursor-pointer"
                              >
                                <Plus className="h-3 w-3" />
                              </button>
                            </div>
                          </div>
                          <select
                            aria-label={`${node.name} activation`}
                            value={node.params.activation ?? 'tanh'}
                            onChange={(e) =>
                              onQuickModifyLayer(node.id, {
                                activation: e.target.value as typeof node.params.activation,
                              })
                            }
                            className="w-full h-7 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 text-[11px] text-[var(--text-primary)] cursor-pointer"
                          >
                            <option value="tanh">Tanh</option>
                            <option value="relu">ReLU</option>
                            <option value="leaky_relu">Leaky ReLU</option>
                            <option value="sigmoid">Sigmoid</option>
                            <option value="linear">Linear</option>
                          </select>
                        </div>
                      ))}
                      {hiddenLayers.length === 0 && (
                        <p className="text-xs text-[var(--text-muted)]">
                          Linear model (Input connected directly to Output).
                        </p>
                      )}
                    </div>

                    <Button
                      variant="tertiary"
                      size="sm"
                      className="w-full justify-center"
                      onClick={onOpenArchitecture}
                    >
                      Open Full Graph Editor
                    </Button>
                  </CollapsibleSection>

                  <CollapsibleSection
                    title="Model Footprint"
                    icon={<Activity className="h-3.5 w-3.5" />}
                    defaultOpen={false}
                    meta={`${summary.totalParams} params`}
                  >
                    <dl className="grid grid-cols-2 gap-y-2 text-xs">
                      <dt className="text-[var(--text-muted)]">Input Shape</dt>
                      <dd className="text-right font-mono tabular-nums">{formatShape(summary.inputShape)}</dd>
                      <dt className="text-[var(--text-muted)]">Output Shape</dt>
                      <dd className="text-right font-mono tabular-nums">{formatShape(summary.outputShape)}</dd>
                      <dt className="text-[var(--text-muted)]">Trainable</dt>
                      <dd className="text-right font-mono tabular-nums">{summary.trainableParams.toLocaleString()}</dd>
                      <dt className="text-[var(--text-muted)]">Est. FLOPs / pass</dt>
                      <dd className="text-right font-mono tabular-nums">{summary.totalFlops.toLocaleString()}</dd>
                    </dl>
                  </CollapsibleSection>
                </>
              )}

              {sidebarTab === 'data' && (
                <>
                  <CollapsibleSection
                    title="Dataset Preset"
                    icon={<Database className="h-3.5 w-3.5" />}
                    meta={DATASET_PRESET_META[datasetConfig.id].name}
                  >
                    <div className="grid grid-cols-2 gap-1.5">
                      {(Object.keys(DATASET_PRESET_META) as DatasetPresetId[]).map((id) => {
                        const meta = DATASET_PRESET_META[id];
                        const active = datasetConfig.id === id;
                        return (
                          <button
                            key={id}
                            type="button"
                            onClick={() => onSelectDatasetPreset(id)}
                            className={`rounded-lg border px-2 py-1.5 text-left text-[11px] font-medium transition-all duration-200 ease-[cubic-bezier(0.22,1,0.36,1)] hover:-translate-y-[1px] active:scale-[0.98] cursor-pointer truncate ${
                              active
                                ? 'border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent)] shadow-xs'
                                : 'border-[var(--border-hairline)] text-[var(--text-secondary)] hover:border-[var(--border-strong)] hover:bg-[var(--bg-subtle)]'
                            }`}
                          >
                            {meta.name}
                          </button>
                        );
                      })}
                    </div>
                  </CollapsibleSection>

                  {!summary.isSpatial && (
                    <CollapsibleSection title="Input Features" meta={`${datasetConfig.features.length} active`}>
                      <div className="flex flex-wrap gap-1.5">
                        {(Object.keys(FEATURE_TRANSFORM_META) as FeatureTransformId[]).map((fid) => {
                          const meta = FEATURE_TRANSFORM_META[fid];
                          const active = datasetConfig.features.includes(fid);
                          return (
                            <button
                              key={fid}
                              type="button"
                              title={meta.description}
                              onClick={() => toggleFeature(fid)}
                              className={`rounded-md border px-2 py-1 font-mono text-[11px] transition-colors cursor-pointer ${
                                active
                                  ? 'border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent)]'
                                  : 'border-[var(--border-hairline)] text-[var(--text-muted)] hover:text-[var(--text-primary)]'
                              }`}
                            >
                              {meta.symbol}
                            </button>
                          );
                        })}
                      </div>
                    </CollapsibleSection>
                  )}

                  <CollapsibleSection title="Sampling & Noise" defaultOpen>
                    <SliderField
                      label="Samples"
                      value={datasetConfig.sampleCount}
                      min={60}
                      max={600}
                      step={20}
                      onChange={(v) => onDatasetChange({ sampleCount: v })}
                    />
                    <SliderField
                      label="Noise"
                      value={datasetConfig.noise}
                      min={0}
                      max={0.5}
                      step={0.02}
                      formatValue={(v) => v.toFixed(2)}
                      onChange={(v) => onDatasetChange({ noise: v })}
                    />
                    {DATASET_PRESET_META[datasetConfig.id].supportsClasses && (
                      <SliderField
                        label="Classes"
                        value={datasetConfig.numClasses}
                        min={2}
                        max={4}
                        step={1}
                        onChange={(v) => onDatasetChange({ numClasses: v })}
                      />
                    )}
                    <SelectField
                      label="Normalization"
                      value={datasetConfig.normalization}
                      options={[
                        { value: 'none', label: 'None' },
                        { value: 'zscore', label: 'Z-Score (Standardize)' },
                        { value: 'minmax', label: 'Min-Max [-1, 1]' },
                      ]}
                      onChange={(v) => onDatasetChange({ normalization: v })}
                    />
                  </CollapsibleSection>
                </>
              )}

              {sidebarTab === 'training' && (
                <>
                  <CollapsibleSection
                    title="Optimization"
                    icon={<SlidersHorizontal className="h-3.5 w-3.5" />}
                    meta={OPTIMIZER_META[trainingConfig.optimizer].label}
                  >
                    <SelectField
                      label="Optimizer"
                      value={trainingConfig.optimizer}
                      tooltip={OPTIMIZER_META[trainingConfig.optimizer].description}
                      options={[
                        { value: 'adam', label: 'Adam' },
                        { value: 'sgd', label: 'SGD' },
                        { value: 'momentum', label: 'Momentum' },
                        { value: 'rmsprop', label: 'RMSProp' },
                      ]}
                      onChange={(v) => onTrainingChange({ optimizer: v })}
                    />
                    <SliderField
                      label="Learning Rate"
                      value={trainingConfig.learningRate}
                      min={0.001}
                      max={0.2}
                      step={0.001}
                      formatValue={(v) => v.toFixed(3)}
                      onChange={(v) => onTrainingChange({ learningRate: v })}
                      tooltip="Step size scaling parameter updates each mini-batch."
                    />
                    <SliderField
                      label="Batch Size"
                      value={trainingConfig.batchSize}
                      min={4}
                      max={64}
                      step={4}
                      onChange={(v) => onTrainingChange({ batchSize: v })}
                    />
                    <div className="space-y-1.5">
                      <span className="text-xs text-[var(--text-secondary)]">Run Mode</span>
                      <SegmentedControl
                        layoutId="playground-run-mode"
                        value={trainingConfig.runMode ?? 'epochs'}
                        onChange={(m) => onTrainingChange({ runMode: m })}
                        ariaLabel="Simulation run mode"
                        className="w-full grid grid-cols-3"
                        options={[
                          { value: 'epochs', label: 'Epochs' },
                          { value: 'continuous', label: 'Live ∞' },
                          { value: 'time', label: 'Timed' },
                        ]}
                      />
                    </div>
                    {(trainingConfig.runMode ?? 'epochs') === 'epochs' && (
                      <SliderField
                        label="Target Epochs"
                        value={trainingConfig.epochs}
                        min={20}
                        max={800}
                        step={10}
                        onChange={(v) => onTrainingChange({ epochs: v })}
                      />
                    )}
                    {(trainingConfig.runMode ?? 'epochs') === 'time' && (
                      <SliderField
                        label="Time Limit"
                        value={trainingConfig.timeLimitSeconds ?? 12}
                        min={3}
                        max={120}
                        step={1}
                        formatValue={(v) => `${v}s`}
                        onChange={(v) => onTrainingChange({ timeLimitSeconds: v })}
                      />
                    )}
                    <SliderField
                      label="Playback Pace"
                      value={trainingConfig.epochPaceMs ?? 0}
                      min={0}
                      max={120}
                      step={5}
                      formatValue={(v) => (v === 0 ? 'Max' : `${v}ms`)}
                      onChange={(v) => onTrainingChange({ epochPaceMs: v })}
                    />
                    {(() => {
                      const est = estimateTrainingSchedule(datasetConfig, summary, trainingConfig);
                      return (
                        <div className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-subtle)]/60 p-2 flex items-center justify-between gap-2 text-[11px]">
                          <div className="min-w-0">
                            <div className="text-[var(--text-muted)]">Est. ({est.complexityTier})</div>
                            <div className="font-mono tabular-nums text-[var(--text-primary)]">
                              {est.recommendedEpochs} ep · {formatDurationEstimate(est.estimatedTotalMs)}
                            </div>
                          </div>
                          <Button
                            variant="secondary"
                            size="sm"
                            className="h-6 px-2 text-[11px]"
                            onClick={() =>
                              onTrainingChange({
                                epochs: est.recommendedEpochs,
                                timeLimitSeconds: est.recommendedTimeSeconds,
                                batchSize: est.recommendedBatchSize,
                              })
                            }
                          >
                            Use Est.
                          </Button>
                        </div>
                      );
                    })()}
                  </CollapsibleSection>

                  <CollapsibleSection title="Regularization & Schedule" defaultOpen={false}>
                    <SelectField
                      label="Regularization"
                      value={trainingConfig.regularization}
                      options={[
                        { value: 'none', label: 'None' },
                        { value: 'l2', label: 'L2 (Weight Decay)' },
                        { value: 'l1', label: 'L1 (Sparsity)' },
                      ]}
                      onChange={(v) => onTrainingChange({ regularization: v })}
                    />
                    {trainingConfig.regularization !== 'none' && (
                      <SliderField
                        label="Penalty Rate"
                        value={trainingConfig.regularizationRate}
                        min={0.0001}
                        max={0.05}
                        step={0.0005}
                        formatValue={(v) => v.toFixed(4)}
                        onChange={(v) => onTrainingChange({ regularizationRate: v })}
                      />
                    )}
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
                    <SwitchField
                      label="Early Stopping"
                      checked={trainingConfig.earlyStoppingEnabled}
                      onChange={(v) => onTrainingChange({ earlyStoppingEnabled: v })}
                      description="Halt when val loss plateaus"
                    />
                  </CollapsibleSection>
                </>
              )}

              {sidebarTab === 'diagnostics' && (
                <>
                  <CollapsibleSection title="Plot Display" defaultOpen>
                    <SwitchField
                      label="Show Validation Points"
                      checked={showVal}
                      onChange={setShowVal}
                      description="Diamond markers"
                    />
                    <SwitchField
                      label="Show Test Points"
                      checked={showTest}
                      onChange={setShowTest}
                      description="Outlined square markers"
                    />
                    <SwitchField
                      label="Contour Line (p=0.5)"
                      checked={showContours}
                      onChange={setShowContours}
                    />
                  </CollapsibleSection>

                  <CollapsibleSection title="Numerical Verification" defaultOpen>
                    <p className="text-xs leading-relaxed text-[var(--text-secondary)]">
                      Run central finite-difference gradient verification against the live analytical backward pass.
                    </p>
                    <Button
                      variant="secondary"
                      size="sm"
                      className="w-full"
                      onClick={onRunGradCheck}
                      disabled={isCheckingGradients}
                    >
                      {isCheckingGradients ? 'Checking...' : 'Run Gradient Check'}
                    </Button>
                  </CollapsibleSection>

                  <CollapsibleSection title="Generalization" defaultOpen>
                    {evaluation?.trainVsValGap ? (
                      <div className="space-y-1.5 text-xs">
                        <div className="font-medium text-[var(--text-primary)] capitalize">
                          {evaluation.trainVsValGap.diagnosis.replace(/_/g, ' ')}
                        </div>
                        <p className="text-[var(--text-muted)] leading-relaxed">
                          {evaluation.trainVsValGap.summary}
                        </p>
                      </div>
                    ) : (
                      <p className="text-xs text-[var(--text-muted)]">
                        Train a few epochs to compute generalization diagnostics.
                      </p>
                    )}
                  </CollapsibleSection>
                </>
              )}
            </div>
          </div>
        )}
      </aside>

      {/* Main Visualization Stage */}
      <main className="flex-1 min-w-0 overflow-y-auto p-4 lg:p-5 space-y-4">
        {/* Top live summary row (single hairline strip, unboxed tabular numbers) */}
        <div className="flex flex-wrap items-center justify-between gap-4 border-b border-[var(--border-hairline)] pb-3">
          <div>
            <h1 className="text-lg font-semibold tracking-tight text-[var(--text-primary)]">
              {dataset.config.name} · {graph.name}
            </h1>
            <p className="text-xs text-[var(--text-muted)] mt-0.5">
              {graph.task === 'binary' ? 'Binary classification' : graph.task === 'multiclass' ? `${dataset.stats.outputDim}-class classification` : 'Nonlinear regression'}
              {' · '}
              {dataset.stats.trainCount} train / {dataset.stats.valCount} val / {dataset.stats.testCount} test
              {' · '}
              {summary.totalParams.toLocaleString()} parameters
            </p>
          </div>
          <div className="flex items-center gap-6 font-mono tabular-nums text-xs">
            <div>
              <div className="text-[10px] font-sans text-[var(--text-muted)]">Epoch</div>
              <div className="text-sm font-semibold text-[var(--text-primary)]" data-testid="epoch-readout">
                {replayFrame ? replayFrame.epoch : epoch}
                {(trainingConfig.runMode ?? 'epochs') === 'continuous' && !replayFrame && (
                  <span className="ml-1 text-[11px] font-normal text-[var(--accent)]">∞</span>
                )}
                {(trainingConfig.runMode ?? 'epochs') === 'epochs' && !replayFrame && (
                  <span className="ml-1 text-[11px] font-normal text-[var(--text-muted)]">
                    / {targetEpochs ?? trainingConfig.epochs}
                  </span>
                )}
                {(trainingConfig.runMode ?? 'epochs') === 'time' && runRemainingMs !== null && !replayFrame && (
                  <span className="ml-1.5 text-[11px] font-normal text-[var(--text-muted)]">
                    {(runRemainingMs / 1000).toFixed(1)}s
                  </span>
                )}
              </div>
              {statusMessage && !replayFrame && status !== 'running' && (
                <div className="text-[10px] font-sans text-[var(--text-muted)] truncate max-w-[160px]" title={statusMessage}>
                  {statusMessage}
                </div>
              )}
            </div>
            <div>
              <div className="text-[10px] font-sans text-[var(--text-muted)]">Train Loss</div>
              <div className="text-sm font-semibold text-[var(--text-primary)]" data-testid="train-loss-readout">
                {activeMetrics ? activeMetrics.trainLoss.toFixed(4) : '—'}
              </div>
            </div>
            <div>
              <div className="text-[10px] font-sans text-[var(--text-muted)]">Val Loss</div>
              <div className="text-sm font-semibold text-[var(--text-primary)]">
                {activeMetrics ? activeMetrics.valLoss.toFixed(4) : '—'}
              </div>
            </div>
            <div>
              <div className="text-[10px] font-sans text-[var(--text-muted)]">Val {metricLabel}</div>
              <div className="text-sm font-semibold text-[var(--accent)]" data-testid="val-acc-readout">
                {activeMetrics ? `${(activeMetrics.valAcc * 100).toFixed(1)}%` : '—'}
              </div>
            </div>
          </div>
        </div>

        {/* Center primary split: Decision Boundary (or Spatial View) + Network Diagram */}
        {summary.isSpatial ? (
          <SpatialFilterView dataset={dataset} layers={layers} />
        ) : (
          <div className="grid grid-cols-1 xl:grid-cols-[minmax(290px,350px)_1fr] gap-4 items-start">
            <div className="space-y-2" data-tour="decision-surface">
              <div className="flex items-center justify-between px-0.5">
                <span className="text-xs font-medium text-[var(--text-secondary)]">
                  Decision Surface
                </span>
                <span className="text-[11px] text-[var(--text-muted)]">
                  ● Train · ◆ Val · □ Test
                </span>
              </div>
              <DecisionBoundaryCanvas
                dataset={dataset}
                boundary={boundary}
                theme={theme}
                showTest={showTest}
                showVal={showVal}
                showContours={showContours}
              />
            </div>

            <div className="space-y-3 min-w-0" data-tour="computational-graph">
              <div className="flex items-center justify-between gap-2 px-0.5">
                <span className="text-xs font-medium text-[var(--text-secondary)]">
                  Computational Graph
                </span>
                <div className="flex items-center gap-2">
                  <span className="hidden sm:inline text-[11px] text-[var(--text-muted)]">
                    Click any node or edge to inspect
                  </span>
                  <Button
                    variant="secondary"
                    size="sm"
                    className="h-6 px-2 text-[11px]"
                    onClick={handleExportTopologyPng}
                    disabled={exportingPng}
                    aria-label="Export neural network diagram as PNG"
                  >
                    {exportingPng ? <LoadingSpinner size="xs" /> : <Download className="h-3 w-3" />}
                    PNG
                  </Button>
                </div>
              </div>
              <NetworkDiagram
                graph={graph}
                layers={layers}
                selection={selection}
                onSelect={onSelect}
                theme={theme}
              />

              {/* Live training curves */}
              <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                <MetricsChart
                  title="Loss"
                  series={lossSeries}
                  formatY={(v) => v.toFixed(3)}
                  height={166}
                />
                <MetricsChart
                  title={metricLabel}
                  series={accSeries}
                  formatY={(v) => `${(v * 100).toFixed(0)}%`}
                  yMaxClamp={1}
                  height={166}
                />
              </div>
            </div>
          </div>
        )}

        {/* Deterministic Replay Scrubber (appears once training frames exist) */}
        {replayFrames.length > 1 && (
          <div className="rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-4 py-2.5 flex flex-wrap items-center gap-4">
            <div className="text-xs font-medium text-[var(--text-secondary)] whitespace-nowrap">
              Epoch Replay
            </div>
            <input
              type="range"
              aria-label="Replay epoch scrubber"
              min={0}
              max={replayFrames.length - 1}
              value={activeReplayIndex ?? replayFrames.length - 1}
              onChange={(e) => {
                const idx = Number(e.target.value);
                onReplayChange(idx === replayFrames.length - 1 ? null : idx);
              }}
              className="flex-1 min-w-[160px] accent-[var(--accent)] cursor-pointer"
            />
            <span className="font-mono text-xs tabular-nums text-[var(--text-primary)] whitespace-nowrap">
              {activeReplayIndex !== null
                ? `Viewing ep ${replayFrames[activeReplayIndex].epoch} / ${epoch}`
                : `Live (ep ${epoch})`}
            </span>
            {activeReplayIndex !== null && (
              <Button variant="tertiary" size="sm" onClick={() => onReplayChange(null)}>
                Jump to Live
              </Button>
            )}
          </div>
        )}

        {summary.isSpatial && (
          <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
            <MetricsChart title="Loss" series={lossSeries} formatY={(v) => v.toFixed(3)} height={170} />
            <MetricsChart
              title={metricLabel}
              series={accSeries}
              formatY={(v) => `${(v * 100).toFixed(0)}%`}
              height={170}
            />
          </div>
        )}
      </main>

      {/* Right contextual inspector panel */}
      <aside
        data-tour="inspector-panel"
        className={`hidden xl:flex flex-col border-l border-[var(--border-hairline)] bg-[var(--bg-surface)] shrink-0 transition-all ${
          inspectorOpen ? 'w-[258px]' : 'w-10'
        }`}
      >
        {!inspectorOpen ? (
          <div className="flex flex-col items-center p-1.5">
            <Button
              variant="icon"
              size="icon"
              onClick={() => setInspectorOpen(true)}
              aria-label="Expand inspector"
            >
              <ChevronLeft className="h-4 w-4" />
            </Button>
          </div>
        ) : (
          <div className="flex flex-col h-full">
            <div className="flex items-center justify-between border-b border-[var(--border-hairline)] px-3 py-2.5">
              <span className="text-xs font-medium text-[var(--text-primary)]">Inspector</span>
              <Button
                variant="icon"
                size="icon"
                className="h-7 w-7"
                onClick={() => setInspectorOpen(false)}
                aria-label="Collapse inspector"
              >
                <ChevronRight className="h-3.5 w-3.5" />
              </Button>
            </div>

            <div className="flex-1 overflow-y-auto p-3 space-y-4 text-xs">
              {selection.kind === 'connection' && (() => {
                const dst = layers.find((l) => l.id === selection.targetLayerId);
                const si = selection.sourceNeuronIndex ?? 0;
                const ti = selection.targetNeuronIndex ?? 0;
                const w = dst?.weights?.[ti]?.[si] ?? 0;
                const g = dst?.gradients?.[ti]?.[si] ?? 0;
                return (
                  <div className="space-y-2.5">
                    <div>
                      <div className="text-[11px] text-[var(--text-muted)]">Selected Connection</div>
                      <div className="font-medium text-[var(--text-primary)] mt-0.5">
                        n{si} → {dst?.name} n{ti}
                      </div>
                    </div>
                    <dl className="grid grid-cols-2 gap-y-2 border-t border-[var(--border-hairline)] pt-2.5">
                      <dt className="text-[var(--text-muted)]">Weight</dt>
                      <dd className="text-right font-mono tabular-nums">{w.toFixed(5)}</dd>
                      <dt className="text-[var(--text-muted)]">Gradient ∂L/∂w</dt>
                      <dd className="text-right font-mono tabular-nums">{g.toFixed(5)}</dd>
                      <dt className="text-[var(--text-muted)]">Sign</dt>
                      <dd className="text-right">{w >= 0 ? 'Excitatory (+)' : 'Inhibitory (−)'}</dd>
                    </dl>
                  </div>
                );
              })()}

              {selection.kind === 'neuron' && selectedLayer && (() => {
                const ni = selection.neuronIndex ?? 0;
                const act = selectedLayer.lastActivations?.[ni] ?? 0;
                const bias = selectedLayer.biases?.[ni];
                const bGrad = selectedLayer.biasGradients?.[ni];
                const incoming = selectedLayer.weights?.[ni] ?? [];
                return (
                  <div className="space-y-2.5">
                    <div>
                      <div className="text-[11px] text-[var(--text-muted)]">Selected Neuron</div>
                      <div className="font-medium text-[var(--text-primary)] mt-0.5">
                        {selectedLayer.name} · Unit {ni}
                      </div>
                    </div>
                    <dl className="grid grid-cols-2 gap-y-2 border-t border-[var(--border-hairline)] pt-2.5">
                      <dt className="text-[var(--text-muted)]">Activation</dt>
                      <dd className="text-right font-mono tabular-nums">{act.toFixed(4)}</dd>
                      {bias !== undefined && (
                        <>
                          <dt className="text-[var(--text-muted)]">Bias</dt>
                          <dd className="text-right font-mono tabular-nums">{bias.toFixed(4)}</dd>
                        </>
                      )}
                      {bGrad !== undefined && (
                        <>
                          <dt className="text-[var(--text-muted)]">∂L/∂b</dt>
                          <dd className="text-right font-mono tabular-nums">{bGrad.toFixed(5)}</dd>
                        </>
                      )}
                    </dl>
                    {incoming.length > 0 && (
                      <div className="border-t border-[var(--border-hairline)] pt-2.5 space-y-1.5">
                        <div className="text-[11px] text-[var(--text-muted)]">
                          Incoming Weights ({incoming.length})
                        </div>
                        <div className="space-y-1">
                          {incoming.slice(0, 10).map((wv, idx) => (
                            <div key={idx} className="flex items-center justify-between font-mono text-[11px] tabular-nums">
                              <span className="text-[var(--text-muted)]">w[{idx}]</span>
                              <span className={wv >= 0 ? 'text-[var(--accent)]' : 'text-amber-600 dark:text-amber-400'}>
                                {wv >= 0 ? '+' : ''}
                                {wv.toFixed(4)}
                              </span>
                            </div>
                          ))}
                        </div>
                      </div>
                    )}
                  </div>
                );
              })()}

              {(selection.kind === 'none' || selection.kind === 'layer') && selectedLayer && (
                <div className="space-y-2.5">
                  <div>
                    <div className="text-[11px] text-[var(--text-muted)]">Layer Summary</div>
                    <div className="font-medium text-[var(--text-primary)] mt-0.5">
                      {selectedLayer.name}
                    </div>
                  </div>
                  <dl className="grid grid-cols-2 gap-y-2 border-t border-[var(--border-hairline)] pt-2.5">
                    <dt className="text-[var(--text-muted)]">Type</dt>
                    <dd className="text-right font-mono">{selectedLayer.type}</dd>
                    <dt className="text-[var(--text-muted)]">In Shape</dt>
                    <dd className="text-right font-mono tabular-nums">{formatShape(selectedLayer.inputShape)}</dd>
                    <dt className="text-[var(--text-muted)]">Out Shape</dt>
                    <dd className="text-right font-mono tabular-nums">{formatShape(selectedLayer.outputShape)}</dd>
                    {selectedLayer.weightStd !== undefined && (
                      <>
                        <dt className="text-[var(--text-muted)]">Weight μ / σ</dt>
                        <dd className="text-right font-mono tabular-nums">
                          {selectedLayer.weightMean?.toFixed(2)} / {selectedLayer.weightStd.toFixed(2)}
                        </dd>
                      </>
                    )}
                    {selectedLayer.gradMeanAbs !== undefined && (
                      <>
                        <dt className="text-[var(--text-muted)]">Mean |∇W|</dt>
                        <dd className="text-right font-mono tabular-nums">
                          {selectedLayer.gradMeanAbs.toExponential(2)}
                        </dd>
                      </>
                    )}
                    {selectedLayer.deadNeuronRatio !== undefined && (
                      <>
                        <dt className="text-[var(--text-muted)]">Zero Act.</dt>
                        <dd className="text-right font-mono tabular-nums">
                          {(selectedLayer.deadNeuronRatio * 100).toFixed(0)}%
                        </dd>
                      </>
                    )}
                  </dl>
                </div>
              )}

              {/* Live training status */}
              <div className="border-t border-[var(--border-hairline)] pt-3 space-y-2">
                <div className="text-[11px] text-[var(--text-muted)]">Run Telemetry</div>
                <dl className="grid grid-cols-2 gap-y-1.5 text-xs">
                  <dt className="text-[var(--text-muted)]">State</dt>
                  <dd className="text-right capitalize font-medium text-[var(--text-primary)]">
                    {status.replace(/_/g, ' ')}
                  </dd>
                  <dt className="text-[var(--text-muted)]">Grad Norm</dt>
                  <dd className="text-right font-mono tabular-nums">
                    {metrics ? metrics.gradNorm.toFixed(4) : '—'}
                  </dd>
                  <dt className="text-[var(--text-muted)]">Learning Rate</dt>
                  <dd className="text-right font-mono tabular-nums">
                    {metrics ? metrics.learningRate.toFixed(4) : trainingConfig.learningRate.toFixed(4)}
                  </dd>
                </dl>
              </div>
            </div>
          </div>
        )}
      </aside>
    </div>
  );
}
