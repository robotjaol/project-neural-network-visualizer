import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { AnimatePresence, motion } from 'framer-motion';
import { Toaster, toast } from 'sonner';
import {
  AlertTriangle,
  BookOpen,
  Code2,
  Command,
  Compass,
  Menu,
  Moon,
  Pause,
  Play,
  RotateCcw,
  Save,
  StepForward,
  Sun,
  X,
} from 'lucide-react';
import type {
  ComputationalGraph,
  DatasetConfig,
  DatasetPresetId,
  ExperimentRecord,
  SelectionTarget,
  TrainingConfig,
  WorkspaceId,
} from './domain/types';
import {
  DATASET_PRESET_META,
  DEFAULT_DATASET_CONFIG,
  DEFAULT_TRAINING_CONFIG,
  SCHEMA_VERSION,
} from './domain/config';
import { generateDataset } from './datasets/generators';
import {
  alignGraphToDataset,
  analyzeArchitectureChange,
  buildSequentialEdges,
  validateAndInferGraph,
} from './engine/graph';
import { ARCHITECTURE_PRESETS } from './engine/sampleArchitectures';
import type { ProjectTemplate } from './engine/trainingPlanner';
import { useTrainingEngine } from './training/useTrainingEngine';
import {
  buildWorkspaceHash,
  createExperimentId,
  duplicateExperiment,
  parseWorkspaceHash,
} from './services/experiments';
import {
  loadExperiments,
  loadTheme,
  loadWorkspaceState,
  saveExperiments,
  saveTheme,
  saveWorkspaceState,
} from './services/storage';
import { PlaygroundWorkspace } from './workspaces/PlaygroundWorkspace';
import { ArchitectureWorkspace } from './workspaces/ArchitectureWorkspace';
import { DatasetsWorkspace } from './workspaces/DatasetsWorkspace';
import { TrainingWorkspace } from './workspaces/TrainingWorkspace';
import { WeightsWorkspace } from './workspaces/WeightsWorkspace';
import { ExperimentsWorkspace } from './workspaces/ExperimentsWorkspace';
import { DocsWorkspace } from './workspaces/DocsWorkspace';
import { ExportModal } from './components/ExportModal';
import { OnboardingModal } from './components/OnboardingModal';
import { GuidedTour } from './components/GuidedTour';
import { WelcomeScreen } from './components/WelcomeScreen';
import { CommandPalette } from './components/ui/CommandPalette';
import { Button } from './components/ui/Button';
import { ErrorBoundary } from './components/ui/ErrorBoundary';
import { TopLoadingBar, WorkspaceSkeleton } from './components/ui/Skeleton';

const NAV_ITEMS: { id: WorkspaceId; label: string }[] = [
  { id: 'playground', label: 'Playground' },
  { id: 'architecture', label: 'Architecture' },
  { id: 'datasets', label: 'Datasets' },
  { id: 'training', label: 'Training' },
  { id: 'weights', label: 'Weights' },
  { id: 'experiments', label: 'Experiments' },
  { id: 'docs', label: 'Docs' },
];

function createInitialState() {
  const persisted = loadWorkspaceState();
  if (persisted) {
    return {
      graph: persisted.graph,
      datasetConfig: persisted.datasetConfig,
      trainingConfig: persisted.trainingConfig,
    };
  }
  const datasetConfig: DatasetConfig = { ...DEFAULT_DATASET_CONFIG };
  const initialDs = generateDataset(datasetConfig);
  const graph = ARCHITECTURE_PRESETS[0].build(
    initialDs.stats.inputShape,
    initialDs.stats.outputDim,
    initialDs.stats.task
  );
  const trainingConfig: TrainingConfig = { ...DEFAULT_TRAINING_CONFIG };
  return { graph, datasetConfig, trainingConfig };
}

export default function App() {
  const [initState] = useState(createInitialState);
  const [graph, setGraph] = useState<ComputationalGraph>(initState.graph);
  const [datasetConfig, setDatasetConfig] = useState<DatasetConfig>(initState.datasetConfig);
  const [trainingConfig, setTrainingConfig] = useState<TrainingConfig>(initState.trainingConfig);
  const [experiments, setExperiments] = useState<ExperimentRecord[]>(() => loadExperiments());
  const [workspace, setWorkspace] = useState<WorkspaceId>(() => parseWorkspaceHash().workspace ?? 'playground');
  const [theme, setTheme] = useState<'light' | 'dark'>(() => loadTheme());
  const [selection, setSelection] = useState<SelectionTarget>({ kind: 'none' });
  const [commandOpen, setCommandOpen] = useState(false);
  const [exportOpen, setExportOpen] = useState(false);
  const [guideOpen, setGuideOpen] = useState(false);
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [isTransitioning, setIsTransitioning] = useState(false);
  const [tourActive, setTourActive] = useState(false);
  const [tourStep, setTourStep] = useState(0);
  const [showWelcome, setShowWelcome] = useState(true);

  const startGuidedTour = useCallback(() => {
    setGuideOpen(false);
    setTourStep(0);
    setTourActive(true);
  }, []);

  const navigateWorkspace = useCallback(
    (next: WorkspaceId) => {
      if (next === workspace) return;
      setIsTransitioning(true);
      setWorkspace(next);
      window.setTimeout(() => setIsTransitioning(false), 180);
    },
    [workspace]
  );

  const dataset = useMemo(() => generateDataset(datasetConfig), [datasetConfig]);
  const { graph: inferredGraph, summary } = useMemo(() => validateAndInferGraph(graph), [graph]);

  const engine = useTrainingEngine(inferredGraph, datasetConfig, trainingConfig);

  // Sync theme class on <html>
  useEffect(() => {
    const root = document.documentElement;
    if (theme === 'dark') {
      root.classList.add('dark');
    } else {
      root.classList.remove('dark');
    }
    saveTheme(theme);
  }, [theme]);

  // Persist workspace state & URL hash
  useEffect(() => {
    saveWorkspaceState(graph, datasetConfig, trainingConfig);
  }, [graph, datasetConfig, trainingConfig]);

  const prevStatusRef = useRef(engine.status);
  useEffect(() => {
    const prev = prevStatusRef.current;
    prevStatusRef.current = engine.status;
    if (prev === 'running' && (engine.status === 'completed' || engine.status === 'early_stopped')) {
      toast.info(engine.statusMessage ?? (engine.status === 'early_stopped' ? 'Early stopping triggered.' : 'Training run completed.'));
    }
  }, [engine.status, engine.statusMessage]);

  useEffect(() => {
    saveExperiments(experiments);
  }, [experiments]);

  useEffect(() => {
    const hash = buildWorkspaceHash(workspace);
    if (window.location.hash !== hash) {
      window.history.replaceState(null, '', hash);
    }
  }, [workspace]);

  // Deep link to experiment on boot if present
  useEffect(() => {
    const { experimentId } = parseWorkspaceHash();
    if (!experimentId) return;
    const found = experiments.find((e) => e.id === experimentId);
    if (found) {
      setGraph(found.graph);
      setDatasetConfig(found.datasetConfig);
      setTrainingConfig(found.trainingConfig);
      engine.reinit(found.graph, found.datasetConfig, found.trainingConfig, found.modelState);
    }
    // Run once on mount
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Global keyboard shortcuts (Cmd/Ctrl+K palette, Space play/pause in playground)
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        setCommandOpen((o) => !o);
        return;
      }
      if (
        e.key === ' ' &&
        workspace === 'playground' &&
        !(e.target instanceof HTMLInputElement) &&
        !(e.target instanceof HTMLTextAreaElement) &&
        !(e.target instanceof HTMLSelectElement)
      ) {
        e.preventDefault();
        if (engine.status === 'running') engine.pause();
        else engine.start();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [engine, workspace]);

  const handleTrainingChange = useCallback(
    (patch: Partial<TrainingConfig>) => {
      setTrainingConfig((prev) => {
        const next = { ...prev, ...patch };
        engine.updateConfig(next);
        return next;
      });
    },
    [engine]
  );

  const handleDatasetChange = useCallback(
    (patch: Partial<DatasetConfig>) => {
      setDatasetConfig((prev) => {
        const next: DatasetConfig = {
          ...prev,
          ...patch,
          customCsvData: 'customCsvData' in patch ? patch.customCsvData : patch.id ? undefined : prev.customCsvData,
        };
        const nextDs = generateDataset(next);
        const shapeChanged =
          nextDs.stats.inputShape.join(',') !== dataset.stats.inputShape.join(',') ||
          nextDs.stats.outputDim !== dataset.stats.outputDim ||
          nextDs.stats.task !== dataset.stats.task;

        if (shapeChanged) {
          const aligned = alignGraphToDataset(
            graph,
            nextDs.stats.inputShape,
            nextDs.stats.outputDim,
            nextDs.stats.task
          );
          const nextLoss =
            nextDs.stats.task === 'regression'
              ? 'mse'
              : nextDs.stats.task === 'multiclass'
                ? 'categorical_crossentropy'
                : 'binary_crossentropy';
          const nextTc = { ...trainingConfig, loss: nextLoss as TrainingConfig['loss'] };
          setGraph(aligned);
          setTrainingConfig(nextTc);
          engine.reinit(aligned, next, nextTc);
        } else {
          engine.updateDataset(next);
        }
        return next;
      });
    },
    [dataset.stats, engine, graph, trainingConfig]
  );

  const handleSelectDatasetPreset = useCallback(
    (id: DatasetPresetId) => {
      const meta = DATASET_PRESET_META[id];
      const nextDsConfig: DatasetConfig = {
        ...datasetConfig,
        id,
        name: meta.name,
        sampleCount: meta.defaultSamples,
        noise: meta.defaultNoise,
        numClasses: meta.task === 'multiclass' ? 3 : 2,
        customCsvData: undefined,
      };
      const nextDs = generateDataset(nextDsConfig);
      let nextGraph: ComputationalGraph;
      if (meta.isSpatial) {
        nextGraph = ARCHITECTURE_PRESETS.find((p) => p.id === 'spatial_convnet')!.build(
          nextDs.stats.inputShape,
          nextDs.stats.outputDim,
          nextDs.stats.task
        );
      } else if (summary.isSpatial) {
        nextGraph = ARCHITECTURE_PRESETS[0].build(
          nextDs.stats.inputShape,
          nextDs.stats.outputDim,
          nextDs.stats.task
        );
      } else {
        nextGraph = alignGraphToDataset(
          graph,
          nextDs.stats.inputShape,
          nextDs.stats.outputDim,
          nextDs.stats.task
        );
      }
      const nextTc: TrainingConfig = {
        ...trainingConfig,
        loss: meta.recommendedLoss,
      };
      setDatasetConfig(nextDsConfig);
      setGraph(nextGraph);
      setTrainingConfig(nextTc);
      engine.reinit(nextGraph, nextDsConfig, nextTc);
      toast.success(`Loaded ${meta.name} dataset`);
    },
    [datasetConfig, engine, graph, summary.isSpatial, trainingConfig]
  );

  const handleSelectPresetArch = useCallback(
    (presetId: string, overrideDatasetId?: DatasetPresetId) => {
      const preset = ARCHITECTURE_PRESETS.find((p) => p.id === presetId);
      if (!preset) return;
      const targetDsId = overrideDatasetId ?? (preset.id === 'spatial_convnet' ? 'spatial_grid' : datasetConfig.id === 'spatial_grid' ? preset.recommendedDataset : datasetConfig.id);
      const dsMeta = DATASET_PRESET_META[targetDsId];
      const nextDsConfig: DatasetConfig = {
        ...datasetConfig,
        id: targetDsId,
        name: dsMeta.name,
        customCsvData: undefined,
      };
      const nextDs = generateDataset(nextDsConfig);
      const nextGraph = preset.build(
        nextDs.stats.inputShape,
        nextDs.stats.outputDim,
        nextDs.stats.task
      );
      const nextTc: TrainingConfig = {
        ...trainingConfig,
        learningRate: preset.recommendedLR,
        loss: dsMeta.recommendedLoss,
      };
      setDatasetConfig(nextDsConfig);
      setGraph(nextGraph);
      setTrainingConfig(nextTc);
      engine.reinit(nextGraph, nextDsConfig, nextTc);
      setWorkspace('playground');
      toast.success(`Loaded ${preset.name}`);
    },
    [datasetConfig, engine, trainingConfig]
  );

  const handleLaunchProjectTemplate = useCallback(
    (tpl: ProjectTemplate) => {
      const preset = ARCHITECTURE_PRESETS.find((p) => p.id === tpl.presetId);
      if (!preset) return;
      const dsMeta = DATASET_PRESET_META[tpl.datasetId];
      const nextDsConfig: DatasetConfig = {
        ...datasetConfig,
        id: tpl.datasetId,
        name: dsMeta.name,
        sampleCount: tpl.sampleCount ?? dsMeta.defaultSamples,
        noise: tpl.noise ?? dsMeta.defaultNoise,
        features: tpl.features ?? ['x1', 'x2'],
        numClasses: dsMeta.task === 'multiclass' ? 3 : 2,
        customCsvData: undefined,
      };
      const nextDs = generateDataset(nextDsConfig);
      const nextGraph = preset.build(
        nextDs.stats.inputShape,
        nextDs.stats.outputDim,
        nextDs.stats.task
      );
      const nextTc: TrainingConfig = {
        ...trainingConfig,
        loss: dsMeta.recommendedLoss,
        learningRate: preset.recommendedLR,
        ...tpl.trainingPatch,
      };
      setDatasetConfig(nextDsConfig);
      setGraph(nextGraph);
      setTrainingConfig(nextTc);
      engine.reinit(nextGraph, nextDsConfig, nextTc);
      toast.success(`Loaded template: ${tpl.name}`);
    },
    [datasetConfig, engine, trainingConfig]
  );

  const handleApplyArchitecture = useCallback(
    (nextGraph: ComputationalGraph, preserveWeights: boolean) => {
      const impact = analyzeArchitectureChange(graph, nextGraph);
      setGraph(nextGraph);
      engine.hotSwap(nextGraph, preserveWeights, trainingConfig);
      toast.success(
        preserveWeights
          ? `Hot-swapped architecture (${impact.preservedLayerIds.length} layers preserved)`
          : 'Architecture applied and reinitialized'
      );
    },
    [engine, graph, trainingConfig]
  );

  const handleQuickModifyLayer = useCallback(
    (layerId: string, patch: Partial<ComputationalGraph['nodes'][number]['params']>) => {
      const nextGraph: ComputationalGraph = {
        ...graph,
        nodes: graph.nodes.map((n) =>
          n.id === layerId ? { ...n, params: { ...n.params, ...patch } } : n
        ),
        updatedAt: new Date().toISOString(),
      };
      const impact = analyzeArchitectureChange(graph, nextGraph);
      setGraph(nextGraph);
      engine.hotSwap(nextGraph, impact.canPreserveWeights, trainingConfig);
    },
    [engine, graph, trainingConfig]
  );

  const handleAddHiddenLayer = useCallback(() => {
    const denseCount = graph.nodes.filter((n) => n.type === 'dense').length;
    if (denseCount >= 6) return;
    const insertIdx = graph.nodes.length - 1;
    const newNode = {
      id: `layer_d_${Date.now().toString(36)}`,
      name: `Hidden ${denseCount + 1}`,
      type: 'dense' as const,
      params: { units: 4, activation: 'tanh' as const, initializer: 'xavier' as const, useBias: true },
      position: { x: 80 + insertIdx * 210, y: 160 },
    };
    const nextNodes = [...graph.nodes.slice(0, insertIdx), newNode, graph.nodes[insertIdx]];
    const nextGraph: ComputationalGraph = {
      ...graph,
      nodes: nextNodes,
      edges: buildSequentialEdges(nextNodes),
      updatedAt: new Date().toISOString(),
    };
    setGraph(nextGraph);
    engine.hotSwap(nextGraph, true, trainingConfig);
  }, [engine, graph, trainingConfig]);

  const handleRemoveHiddenLayer = useCallback(() => {
    const hidden = graph.nodes.filter((n) => n.type === 'dense');
    if (hidden.length === 0) return;
    const lastId = hidden[hidden.length - 1].id;
    const nextNodes = graph.nodes.filter((n) => n.id !== lastId);
    const nextGraph: ComputationalGraph = {
      ...graph,
      nodes: nextNodes,
      edges: buildSequentialEdges(nextNodes),
      updatedAt: new Date().toISOString(),
    };
    setGraph(nextGraph);
    engine.hotSwap(nextGraph, true, trainingConfig);
  }, [engine, graph, trainingConfig]);

  const handleSaveExperiment = useCallback(
    (customName?: string) => {
      const record: ExperimentRecord = {
        id: createExperimentId(),
        name: customName ?? `${dataset.config.name} · ${graph.name} #${experiments.length + 1}`,
        notes: '',
        tags: [dataset.config.id, trainingConfig.optimizer],
        createdAt: new Date().toISOString(),
        graph: JSON.parse(JSON.stringify(graph)),
        datasetConfig: JSON.parse(JSON.stringify(datasetConfig)),
        trainingConfig: JSON.parse(JSON.stringify(trainingConfig)),
        history: engine.history.map((m) => ({ ...m })),
        finalMetrics: engine.metrics ? { ...engine.metrics } : null,
        evaluation: engine.evaluation ? JSON.parse(JSON.stringify(engine.evaluation)) : undefined,
        modelState: engine.latestModelState ?? undefined,
        schemaVersion: SCHEMA_VERSION,
      };
      setExperiments((prev) => [record, ...prev]);
      toast.success(`Saved "${record.name}"`);
    },
    [dataset.config.id, dataset.config.name, datasetConfig, engine.evaluation, engine.history, engine.latestModelState, engine.metrics, experiments.length, graph, trainingConfig]
  );

  const handleLoadExperiment = useCallback(
    (exp: ExperimentRecord) => {
      setGraph(exp.graph);
      setDatasetConfig(exp.datasetConfig);
      setTrainingConfig(exp.trainingConfig);
      engine.reinit(exp.graph, exp.datasetConfig, exp.trainingConfig, exp.modelState);
      setWorkspace('playground');
      toast.success(`Loaded "${exp.name}"`);
    },
    [engine]
  );

  const handleToggleTrain = useCallback(() => {
    if (engine.status === 'running') engine.pause();
    else engine.start();
  }, [engine]);

  return (
    <ErrorBoundary>
      <div className="flex h-screen flex-col overflow-hidden bg-[var(--bg-canvas)] text-[var(--text-primary)]">
        <Toaster position="bottom-right" richColors />
        {showWelcome && (
          <WelcomeScreen
            ready={engine.layers.length > 0}
            onComplete={() => setShowWelcome(false)}
          />
        )}

        {/* Clean single-row 3-zone Top Bar */}
        <header className="sticky top-0 z-30 flex h-12 shrink-0 items-center justify-between gap-6 border-b border-[var(--border-hairline)] glass-surface px-4">
          {/* Zone 1: Brand icon + wordmark */}
          <button
            type="button"
            onClick={() => navigateWorkspace('playground')}
            className="flex items-center gap-2 whitespace-nowrap shrink-0 cursor-pointer transition-transform duration-150 hover:scale-[1.02] active:scale-[0.98] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)]/40 rounded-md"
          >
            <img
              src="/favicon.svg"
              alt="TensorField"
              className="h-6 w-6 rounded-md shrink-0 transition-transform duration-200 hover:rotate-3"
            />
            <span className="font-semibold tracking-tight text-[15px] text-[var(--text-primary)]">
              TensorField
            </span>
          </button>

          {/* Zone 2: Desktop Navigation */}
          <nav className="hidden md:flex items-center gap-1" aria-label="Primary workspaces">
            {NAV_ITEMS.map((item) => {
              const active = workspace === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => navigateWorkspace(item.id)}
                  className={`nav-item relative px-2.5 py-1.5 text-[13px] font-medium whitespace-nowrap shrink-0 cursor-pointer rounded-md focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)]/40 ${
                    active
                      ? 'text-[var(--text-primary)]'
                      : 'text-[var(--text-muted)] hover:text-[var(--text-primary)]'
                  }`}
                >
                  {active && (
                    <motion.span
                      layoutId="nav-underline"
                      transition={{ type: 'spring', stiffness: 460, damping: 36 }}
                      className="absolute inset-x-2 -bottom-[9px] h-[2px] rounded-full bg-[var(--accent)]"
                    />
                  )}
                  {item.label}
                </button>
              );
            })}
          </nav>

          {/* Zone 3: Primary action + mobile menu */}
          <div className="flex items-center gap-2 shrink-0">
            <Button
              variant="primary"
              size="sm"
              onClick={handleToggleTrain}
              data-testid="primary-train-button"
              data-tour="train-button"
            >
              {engine.status === 'running' ? (
                <>
                  <Pause className="h-3.5 w-3.5" />
                  Pause
                </>
              ) : (
                <>
                  <Play className="h-3.5 w-3.5" />
                  {engine.epoch > 0 ? 'Resume' : 'Train'}
                </>
              )}
            </Button>
            <Button
              variant="icon"
              size="icon"
              className="md:hidden h-8 w-8"
              aria-label="Toggle navigation menu"
              onClick={() => setMobileMenuOpen((o) => !o)}
            >
              {mobileMenuOpen ? <X className="h-4 w-4" /> : <Menu className="h-4 w-4" />}
            </Button>
          </div>
        </header>

        {/* Mobile navigation drawer */}
        {mobileMenuOpen && (
          <nav className="md:hidden border-b border-[var(--border-hairline)] bg-[var(--bg-surface)] px-3 py-2 flex flex-wrap gap-1.5">
            {NAV_ITEMS.map((item) => (
              <button
                key={item.id}
                type="button"
                onClick={() => {
                  setWorkspace(item.id);
                  setMobileMenuOpen(false);
                }}
                className={`px-3 py-1.5 rounded-lg text-xs font-medium cursor-pointer ${
                  workspace === item.id
                    ? 'bg-[var(--accent-soft)] text-[var(--accent)]'
                    : 'text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)]'
                }`}
              >
                {item.label}
              </button>
            ))}
          </nav>
        )}

        {/* Compact Experiment & Transport Toolbar */}
        {workspace !== 'docs' && (
          <div className="flex h-10 shrink-0 items-center justify-between gap-3 border-b border-[var(--border-hairline)] bg-[var(--bg-surface)] px-4 overflow-x-auto">
            <div className="flex items-center gap-1.5 shrink-0" data-tour="quick-toolbar">
              <Button variant="icon" size="icon" className="h-7 w-7" onClick={engine.step} title="Step 1 epoch" aria-label="Step one epoch">
                <StepForward className="h-3.5 w-3.5" />
              </Button>
              <Button variant="icon" size="icon" className="h-7 w-7" onClick={() => engine.reset()} title="Reset weights" aria-label="Reset weights">
                <RotateCcw className="h-3.5 w-3.5" />
              </Button>
              <div className="mx-1 h-4 w-[1px] bg-[var(--border-hairline)]" />
              <select
                aria-label="Quick dataset selector"
                value={datasetConfig.id}
                onChange={(e) => handleSelectDatasetPreset(e.target.value as DatasetPresetId)}
                className="h-7 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-canvas)] px-2 text-xs text-[var(--text-primary)] cursor-pointer outline-none"
              >
                {(Object.keys(DATASET_PRESET_META) as DatasetPresetId[]).map((id) => (
                  <option key={id} value={id}>
                    {DATASET_PRESET_META[id].name}
                  </option>
                ))}
              </select>
              <select
                aria-label="Quick architecture preset"
                value={ARCHITECTURE_PRESETS.some((p) => p.name.startsWith(graph.name)) ? ARCHITECTURE_PRESETS.find((p) => p.name.startsWith(graph.name))!.id : ''}
                onChange={(e) => {
                  if (e.target.value) handleSelectPresetArch(e.target.value);
                }}
                className="hidden sm:block h-7 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-canvas)] px-2 text-xs text-[var(--text-primary)] cursor-pointer outline-none"
              >
                <option value="">Custom: {graph.name}</option>
                {ARCHITECTURE_PRESETS.map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.name}
                  </option>
                ))}
              </select>
            </div>

            <div className="flex items-center gap-1 shrink-0" data-tour="export-actions">
              <Button variant="tertiary" size="sm" onClick={() => handleSaveExperiment()}>
                <Save className="h-3.5 w-3.5" />
                <span className="hidden sm:inline">Save Run</span>
              </Button>
              <Button variant="tertiary" size="sm" onClick={() => setExportOpen(true)}>
                <Code2 className="h-3.5 w-3.5" />
                <span className="hidden sm:inline">Export</span>
              </Button>
              <Button
                variant="tertiary"
                size="sm"
                className="hidden sm:inline-flex"
                onClick={startGuidedTour}
                aria-label="Start interactive guided tour"
                title="Interactive Spotlight Tour"
              >
                <Compass className="h-3.5 w-3.5" />
                <span className="hidden lg:inline">Tour</span>
              </Button>
              <Button
                variant="tertiary"
                size="sm"
                className="hidden sm:inline-flex"
                onClick={() => setCommandOpen(true)}
                aria-label="Open command palette"
                title="Command Palette (⌘K)"
              >
                <Command className="h-3.5 w-3.5" />
                <span className="hidden md:inline font-mono text-[11px] text-[var(--text-muted)]">K</span>
              </Button>
              <Button
                variant="icon"
                size="icon"
                className="hidden sm:inline-flex h-7 w-7"
                onClick={() => setGuideOpen(true)}
                aria-label="Open quickstart guide"
                title="Quickstart guide"
              >
                <BookOpen className="h-3.5 w-3.5" />
              </Button>
              <Button
                variant="icon"
                size="icon"
                className="h-7 w-7"
                onClick={() => setTheme((t) => (t === 'dark' ? 'light' : 'dark'))}
                aria-label={`Switch to ${theme === 'dark' ? 'light' : 'dark'} theme`}
                title="Toggle theme"
              >
                {theme === 'dark' ? <Sun className="h-3.5 w-3.5" /> : <Moon className="h-3.5 w-3.5" />}
              </Button>
            </div>
          </div>
        )}

        {/* Inline Error Alert Bar */}
        {engine.error && (
          <div className="flex items-center justify-between gap-3 border-b border-red-200 bg-red-50 px-4 py-2 text-xs text-red-800 dark:border-red-900/50 dark:bg-red-950/60 dark:text-red-200">
            <div className="flex items-center gap-2">
              <AlertTriangle className="h-4 w-4 shrink-0" />
              <span>{engine.error}</span>
            </div>
            <Button variant="tertiary" size="sm" onClick={engine.clearError}>
              Dismiss
            </Button>
          </div>
        )}

        {/* Global ultra-thin indeterminate loading bar */}
        <TopLoadingBar
          active={engine.status === 'running' || isTransitioning || engine.layers.length === 0 || engine.isCheckingGradients}
          label={engine.status === 'running' ? 'Training active' : 'Loading workspace'}
        />

        {/* Active Workspace Viewport */}
        <div className="flex flex-1 min-h-0 min-w-0 w-full overflow-hidden">
          <AnimatePresence mode="wait">
            {isTransitioning || engine.layers.length === 0 ? (
              <WorkspaceSkeleton key={`skel-${workspace}`} workspace={workspace} />
            ) : (
              <motion.div
                key={workspace}
                initial={{ opacity: 0, y: 8 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -4 }}
                transition={{ duration: 0.22, ease: [0.22, 1, 0.36, 1] }}
                className="flex flex-1 min-h-0 min-w-0 w-full overflow-hidden"
              >
          {workspace === 'playground' && (
            <PlaygroundWorkspace
              graph={inferredGraph}
              summary={summary}
              dataset={dataset}
              datasetConfig={datasetConfig}
              trainingConfig={trainingConfig}
              status={engine.status}
              epoch={engine.epoch}
              runRemainingMs={engine.runRemainingMs}
              targetEpochs={engine.targetEpochs}
              statusMessage={engine.statusMessage}
              metrics={engine.metrics}
              history={engine.history}
              layers={engine.layers}
              boundary={engine.boundary}
              evaluation={engine.evaluation}
              replayFrames={engine.replayFrames}
              activeReplayIndex={engine.activeReplayIndex}
              theme={theme}
              selection={selection}
              onSelect={setSelection}
              onDatasetChange={handleDatasetChange}
              onSelectDatasetPreset={handleSelectDatasetPreset}
              onTrainingChange={handleTrainingChange}
              onQuickModifyLayer={handleQuickModifyLayer}
              onAddHiddenLayer={handleAddHiddenLayer}
              onRemoveHiddenLayer={handleRemoveHiddenLayer}
              onSelectPresetArch={(id) => handleSelectPresetArch(id)}
              onReplayChange={engine.setReplayIndex}
              onOpenArchitecture={() => setWorkspace('architecture')}
              onRunGradCheck={() => {
                engine.runGradCheck();
                setWorkspace('training');
              }}
              isCheckingGradients={engine.isCheckingGradients}
            />
          )}

          {workspace === 'architecture' && (
            <ArchitectureWorkspace
              graph={inferredGraph}
              theme={theme}
              onApplyGraph={handleApplyArchitecture}
            />
          )}

          {workspace === 'datasets' && (
            <DatasetsWorkspace
              dataset={dataset}
              datasetConfig={datasetConfig}
              theme={theme}
              onSelectPreset={handleSelectDatasetPreset}
              onDatasetChange={handleDatasetChange}
            />
          )}

          {workspace === 'training' && (
            <TrainingWorkspace
              task={inferredGraph.task}
              datasetConfig={datasetConfig}
              summary={summary}
              status={engine.status}
              statusMessage={engine.statusMessage}
              epoch={engine.epoch}
              metrics={engine.metrics}
              history={engine.history}
              trainingConfig={trainingConfig}
              elapsedTotalMs={engine.elapsedTotalMs}
              runRemainingMs={engine.runRemainingMs}
              targetEpochs={engine.targetEpochs}
              epochsPerSec={engine.epochsPerSec}
              checkpoints={engine.checkpoints}
              gradientReport={engine.gradientReport}
              isCheckingGradients={engine.isCheckingGradients}
              theme={theme}
              onTrainingChange={handleTrainingChange}
              onLaunchTemplate={handleLaunchProjectTemplate}
              onStart={engine.start}
              onPause={engine.pause}
              onStop={engine.stop}
              onStep={engine.step}
              onReset={() => engine.reset()}
              onSaveCheckpoint={() => {
                engine.saveCheckpoint();
                toast.success(`Checkpoint saved at epoch ${engine.epoch}`);
              }}
              onRestoreCheckpoint={(cp) => {
                engine.restoreCheckpoint(cp);
                toast.success(`Restored checkpoint "${cp.label}"`);
              }}
              onDeleteCheckpoint={engine.deleteCheckpoint}
              onRunGradCheck={engine.runGradCheck}
            />
          )}

          {workspace === 'weights' && (
            <WeightsWorkspace
              dataset={dataset}
              summary={summary}
              layers={engine.layers}
              evaluation={engine.evaluation}
              theme={theme}
              onEvaluateSplit={engine.evaluate}
            />
          )}

          {workspace === 'experiments' && (
            <ExperimentsWorkspace
              experiments={experiments}
              currentEpoch={engine.epoch}
              onSaveCurrent={handleSaveExperiment}
              onLoadExperiment={handleLoadExperiment}
              onDuplicateExperiment={(exp) => {
                const copy = duplicateExperiment(exp, 'Copy');
                setExperiments((prev) => [copy, ...prev]);
                toast.success(`Duplicated "${exp.name}"`);
              }}
              onBranchExperiment={(exp) => {
                const branch = duplicateExperiment(exp, 'Branch');
                setExperiments((prev) => [branch, ...prev]);
                handleLoadExperiment(branch);
              }}
              onDeleteExperiment={(id) => {
                setExperiments((prev) => prev.filter((e) => e.id !== id));
                toast.success('Experiment deleted');
              }}
              onImportExperiment={(exp) => {
                setExperiments((prev) => [{ ...exp, id: createExperimentId() }, ...prev]);
              }}
            />
          )}

          {workspace === 'docs' && (
            <DocsWorkspace
              onLaunchGuidedExperiment={(presetId, dsId) => handleSelectPresetArch(presetId, dsId)}
            />
          )}
              </motion.div>
            )}
          </AnimatePresence>
        </div>

        {/* Modals & Command Palette */}
        <CommandPalette
          open={commandOpen}
          onOpenChange={setCommandOpen}
          isRunning={engine.status === 'running'}
          theme={theme}
          onNavigate={navigateWorkspace}
          onToggleTrain={handleToggleTrain}
          onStep={engine.step}
          onReset={() => engine.reset()}
          onSaveExperiment={() => handleSaveExperiment()}
          onOpenExport={() => setExportOpen(true)}
          onToggleTheme={() => setTheme((t) => (t === 'dark' ? 'light' : 'dark'))}
          onSelectDataset={handleSelectDatasetPreset}
          onSelectPresetArch={(id) => handleSelectPresetArch(id)}
          onStartTutorial={startGuidedTour}
        />

        <ExportModal
          open={exportOpen}
          onOpenChange={setExportOpen}
          graph={inferredGraph}
          layers={engine.layers}
          dataset={dataset}
          datasetConfig={datasetConfig}
          trainingConfig={trainingConfig}
          history={engine.history}
          theme={theme}
        />

        <OnboardingModal
          open={guideOpen}
          onOpenChange={setGuideOpen}
          onStartTour={startGuidedTour}
          onLaunchPreset={(presetId, dsId) => handleSelectPresetArch(presetId, dsId)}
        />

        <GuidedTour
          active={tourActive}
          stepIndex={tourStep}
          currentWorkspace={workspace}
          onStepChange={setTourStep}
          onNavigateWorkspace={navigateWorkspace}
          onClose={() => setTourActive(false)}
        />
      </div>
    </ErrorBoundary>
  );
}
