import { useCallback, useEffect, useRef, useState } from 'react';
import type {
  BoundaryGridPayload,
  ComputationalGraph,
  DatasetConfig,
  EpochMetrics,
  EvaluationResult,
  GradientCheckReport,
  LayerInspectionData,
  ReplayFrame,
  SerializedModelState,
  TrainingCheckpoint,
  TrainingConfig,
  TrainingStatus,
} from '../domain/types';
import { PERFORMANCE_LIMITS } from '../domain/config';
import type {
  WorkerInboundMessage,
  WorkerOutboundMessage,
  WorkerSnapshotPayload,
} from './training.worker';

export interface UseTrainingEngineResult {
  status: TrainingStatus;
  statusMessage: string | null;
  error: string | null;
  epoch: number;
  metrics: EpochMetrics | null;
  history: EpochMetrics[];
  layers: LayerInspectionData[];
  boundary: BoundaryGridPayload | null;
  evaluation: EvaluationResult | null;
  gradientReport: GradientCheckReport | null;
  isCheckingGradients: boolean;
  checkpoints: TrainingCheckpoint[];
  replayFrames: ReplayFrame[];
  activeReplayIndex: number | null;
  elapsedTotalMs: number;
  activeRunElapsedMs: number;
  runRemainingMs: number | null;
  targetEpochs: number | null;
  epochsPerSec: number;
  latestModelState: SerializedModelState | null;
  start: () => void;
  pause: () => void;
  stop: () => void;
  step: () => void;
  reset: (seed?: number) => void;
  hotSwap: (graph: ComputationalGraph, preserveWeights: boolean, trainingCfg?: TrainingConfig) => void;
  reinit: (graph: ComputationalGraph, datasetCfg: DatasetConfig, trainingCfg: TrainingConfig, restoreState?: SerializedModelState) => void;
  updateConfig: (cfg: TrainingConfig) => void;
  updateDataset: (cfg: DatasetConfig) => void;
  evaluate: (split: 'train' | 'val' | 'test') => void;
  runGradCheck: () => void;
  saveCheckpoint: (label?: string) => void;
  restoreCheckpoint: (cp: TrainingCheckpoint) => void;
  deleteCheckpoint: (id: string) => void;
  setReplayIndex: (idx: number | null) => void;
  clearError: () => void;
}

export function useTrainingEngine(
  initialGraph: ComputationalGraph,
  initialDataset: DatasetConfig,
  initialTraining: TrainingConfig
): UseTrainingEngineResult {
  const workerRef = useRef<Worker | null>(null);
  const [status, setStatus] = useState<TrainingStatus>('idle');
  const [statusMessage, setStatusMessage] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [epoch, setEpoch] = useState(0);
  const [metrics, setMetrics] = useState<EpochMetrics | null>(null);
  const [history, setHistory] = useState<EpochMetrics[]>([]);
  const [layers, setLayers] = useState<LayerInspectionData[]>([]);
  const [boundary, setBoundary] = useState<BoundaryGridPayload | null>(null);
  const [evaluation, setEvaluation] = useState<EvaluationResult | null>(null);
  const [gradientReport, setGradientReport] = useState<GradientCheckReport | null>(null);
  const [isCheckingGradients, setIsCheckingGradients] = useState(false);
  const [checkpoints, setCheckpoints] = useState<TrainingCheckpoint[]>([]);
  const [replayFrames, setReplayFrames] = useState<ReplayFrame[]>([]);
  const [activeReplayIndex, setActiveReplayIndex] = useState<number | null>(null);
  const [elapsedTotalMs, setElapsedTotalMs] = useState(0);
  const [activeRunElapsedMs, setActiveRunElapsedMs] = useState(0);
  const [runRemainingMs, setRunRemainingMs] = useState<number | null>(null);
  const [targetEpochs, setTargetEpochs] = useState<number | null>(null);
  const [epochsPerSec, setEpochsPerSec] = useState(0);
  const [latestModelState, setLatestModelState] = useState<SerializedModelState | null>(null);

  const post = useCallback((msg: WorkerInboundMessage) => {
    workerRef.current?.postMessage(msg);
  }, []);

  const applySnapshot = useCallback((payload: WorkerSnapshotPayload, resetHistory: boolean) => {
    setEpoch(payload.epoch);
    setMetrics(payload.metrics);
    setLayers(payload.layers);
    setElapsedTotalMs(payload.elapsedTotalMs);
    setActiveRunElapsedMs(payload.activeRunElapsedMs ?? 0);
    setRunRemainingMs(payload.runRemainingMs ?? null);
    setTargetEpochs(payload.targetEpochs ?? null);
    setEpochsPerSec(payload.epochsPerSec ?? 0);
    if (payload.evaluation) setEvaluation(payload.evaluation);
    if (payload.modelState) setLatestModelState(payload.modelState);

    let gridCopy: Float32Array | null = null;
    if (payload.boundaryGrid && payload.gridSize) {
      gridCopy = new Float32Array(payload.boundaryGrid);
      setBoundary({
        grid: gridCopy,
        gridSize: payload.gridSize,
        minVal: payload.task === 'regression' ? -1.5 : 0,
        maxVal: payload.task === 'regression' ? 1.5 : 1,
        task: payload.task,
        numClasses: payload.numClasses,
        domain: [-4.6, 4.6],
      });
    } else if (resetHistory) {
      setBoundary(null);
    }

    if (resetHistory) {
      setHistory(payload.epoch > 0 ? [payload.metrics] : []);
      setReplayFrames(
        gridCopy && payload.gridSize
          ? [{ epoch: payload.epoch, metrics: payload.metrics, boundaryGrid: gridCopy, gridSize: payload.gridSize }]
          : []
      );
      setActiveReplayIndex(null);
    } else {
      setHistory((prev) => {
        if (prev.length > 0 && prev[prev.length - 1].epoch === payload.epoch) {
          const copy = prev.slice();
          copy[copy.length - 1] = payload.metrics;
          return copy;
        }
        return [...prev, payload.metrics];
      });
      if (gridCopy && payload.gridSize) {
        setReplayFrames((prev) => {
          const nextFrame: ReplayFrame = {
            epoch: payload.epoch,
            metrics: payload.metrics,
            boundaryGrid: gridCopy!,
            gridSize: payload.gridSize!,
          };
          const combined =
            prev.length > 0 && prev[prev.length - 1].epoch === payload.epoch
              ? [...prev.slice(0, -1), nextFrame]
              : [...prev, nextFrame];
          return combined.length > PERFORMANCE_LIMITS.maxReplayFrames
            ? combined.filter((_, i) => i % 2 === 0 || i === combined.length - 1)
            : combined;
        });
      }
    }
  }, []);

  useEffect(() => {
    const worker = new Worker(new URL('./training.worker.ts', import.meta.url), {
      type: 'module',
    });
    workerRef.current = worker;

    worker.onmessage = (event: MessageEvent<WorkerOutboundMessage>) => {
      const msg = event.data;
      if (msg.type === 'READY') {
        setError(null);
        applySnapshot(msg.payload, msg.payload.epoch === 0);
        return;
      }
      if (msg.type === 'PROGRESS') {
        applySnapshot(msg.payload, false);
        return;
      }
      if (msg.type === 'STATUS') {
        setStatus(msg.status);
        setStatusMessage(msg.message ?? null);
        return;
      }
      if (msg.type === 'CHECKPOINT') {
        setCheckpoints((prev) => [
          {
            id: `cp_${Date.now().toString(36)}`,
            label: msg.label,
            epoch: msg.epoch,
            createdAt: new Date().toISOString(),
            metrics: msg.metrics,
            modelState: msg.modelState,
            boundaryGrid: msg.boundaryGrid,
          },
          ...prev.slice(0, 14),
        ]);
        return;
      }
      if (msg.type === 'EVALUATION') {
        setEvaluation(msg.result);
        return;
      }
      if (msg.type === 'GRADIENT_REPORT') {
        setIsCheckingGradients(false);
        setGradientReport(msg.report);
        return;
      }
      if (msg.type === 'ERROR') {
        setIsCheckingGradients(false);
        setError(msg.message);
        setStatus('error');
      }
    };

    worker.onerror = (ev) => {
      setError(ev.message || 'Training worker crashed unexpectedly.');
      setStatus('error');
    };

    worker.postMessage({
      type: 'INIT',
      graph: initialGraph,
      datasetConfig: initialDataset,
      trainingConfig: initialTraining,
    } satisfies WorkerInboundMessage);

    return () => {
      worker.terminate();
      workerRef.current = null;
    };
    // Initialize worker once on mount; updates flow through postMessage
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const start = useCallback(() => {
    setActiveReplayIndex(null);
    setError(null);
    setStatusMessage(null);
    post({ type: 'START' });
  }, [post]);

  const pause = useCallback(() => post({ type: 'PAUSE' }), [post]);
  const stop = useCallback(() => post({ type: 'STOP' }), [post]);
  const step = useCallback(() => {
    setActiveReplayIndex(null);
    setError(null);
    post({ type: 'STEP' });
  }, [post]);

  const reset = useCallback(
    (seed?: number) => {
      setActiveReplayIndex(null);
      setError(null);
      setStatusMessage(null);
      setGradientReport(null);
      post({ type: 'RESET', seed });
    },
    [post]
  );

  const hotSwap = useCallback(
    (graph: ComputationalGraph, preserveWeights: boolean, trainingCfg?: TrainingConfig) => {
      setError(null);
      setActiveReplayIndex(null);
      if (!preserveWeights) {
        setHistory([]);
        setReplayFrames([]);
        setGradientReport(null);
      }
      post({ type: 'HOT_SWAP', graph, preserveWeights, trainingConfig: trainingCfg });
    },
    [post]
  );

  const reinit = useCallback(
    (
      graph: ComputationalGraph,
      datasetCfg: DatasetConfig,
      trainingCfg: TrainingConfig,
      restoreState?: SerializedModelState
    ) => {
      setError(null);
      setStatusMessage(null);
      setHistory([]);
      setReplayFrames([]);
      setActiveReplayIndex(null);
      setGradientReport(null);
      setStatus('idle');
      post({ type: 'INIT', graph, datasetConfig: datasetCfg, trainingConfig: trainingCfg, restoreState });
    },
    [post]
  );

  const updateConfig = useCallback((cfg: TrainingConfig) => post({ type: 'UPDATE_CONFIG', trainingConfig: cfg }), [post]);
  const updateDataset = useCallback((cfg: DatasetConfig) => post({ type: 'UPDATE_DATASET', datasetConfig: cfg }), [post]);
  const evaluate = useCallback((split: 'train' | 'val' | 'test') => post({ type: 'EVALUATE', split }), [post]);

  const runGradCheck = useCallback(() => {
    setIsCheckingGradients(true);
    post({ type: 'GRADIENT_CHECK' });
  }, [post]);

  const saveCheckpoint = useCallback(
    (label?: string) => post({ type: 'REQUEST_SNAPSHOT', label }),
    [post]
  );

  const restoreCheckpoint = useCallback(
    (cp: TrainingCheckpoint) => {
      setActiveReplayIndex(null);
      post({ type: 'RESTORE_STATE', modelState: cp.modelState });
    },
    [post]
  );

  const deleteCheckpoint = useCallback((id: string) => {
    setCheckpoints((prev) => prev.filter((c) => c.id !== id));
  }, []);

  const clearError = useCallback(() => setError(null), []);

  const effectiveBoundary: BoundaryGridPayload | null =
    activeReplayIndex !== null && replayFrames[activeReplayIndex] && boundary
      ? {
          ...boundary,
          grid: replayFrames[activeReplayIndex].boundaryGrid,
          gridSize: replayFrames[activeReplayIndex].gridSize,
        }
      : boundary;

  return {
    status,
    statusMessage,
    error,
    epoch,
    metrics,
    history,
    layers,
    boundary: effectiveBoundary,
    evaluation,
    gradientReport,
    isCheckingGradients,
    checkpoints,
    replayFrames,
    activeReplayIndex,
    elapsedTotalMs,
    activeRunElapsedMs,
    runRemainingMs,
    targetEpochs,
    epochsPerSec,
    latestModelState,
    start,
    pause,
    stop,
    step,
    reset,
    hotSwap,
    reinit,
    updateConfig,
    updateDataset,
    evaluate,
    runGradCheck,
    saveCheckpoint,
    restoreCheckpoint,
    deleteCheckpoint,
    setReplayIndex: setActiveReplayIndex,
    clearError,
  };
}
