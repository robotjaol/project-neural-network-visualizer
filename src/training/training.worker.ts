import type {
  ComputationalGraph,
  DatasetConfig,
  DatasetSplit,
  EpochMetrics,
  EvaluationResult,
  GradientCheckReport,
  LayerInspectionData,
  SerializedModelState,
  TrainingConfig,
} from '../domain/types';
import { PERFORMANCE_LIMITS } from '../domain/config';
import { encodeQueryPoint2D, generateDataset } from '../datasets/generators';
import { evaluateModel } from '../engine/evaluation';
import { runGradientCheck } from '../engine/gradientCheck';
import { NeuralNetwork } from '../engine/model';

export type WorkerInboundMessage =
  | {
      type: 'INIT';
      graph: ComputationalGraph;
      datasetConfig: DatasetConfig;
      trainingConfig: TrainingConfig;
      restoreState?: SerializedModelState;
    }
  | { type: 'START'; maxEpochs?: number }
  | { type: 'PAUSE' }
  | { type: 'STOP' }
  | { type: 'STEP' }
  | { type: 'RESET'; seed?: number }
  | {
      type: 'HOT_SWAP';
      graph: ComputationalGraph;
      preserveWeights: boolean;
      trainingConfig?: TrainingConfig;
    }
  | { type: 'UPDATE_CONFIG'; trainingConfig: TrainingConfig }
  | { type: 'UPDATE_DATASET'; datasetConfig: DatasetConfig }
  | { type: 'EVALUATE'; split: 'train' | 'val' | 'test' }
  | { type: 'GRADIENT_CHECK' }
  | { type: 'REQUEST_SNAPSHOT'; label?: string }
  | { type: 'RESTORE_STATE'; modelState: SerializedModelState };

export interface WorkerSnapshotPayload {
  epoch: number;
  metrics: EpochMetrics;
  layers: LayerInspectionData[];
  boundaryGrid?: Float32Array;
  gridSize?: number;
  numClasses: number;
  task: ComputationalGraph['task'];
  evaluation?: EvaluationResult;
  modelState?: SerializedModelState;
  earlyStopped?: boolean;
  finished?: boolean;
  elapsedTotalMs: number;
  activeRunElapsedMs: number;
  runRemainingMs?: number;
  targetEpochs?: number;
  epochsPerSec: number;
  checkpointLabel?: string;
}

export type WorkerOutboundMessage =
  | { type: 'READY'; payload: WorkerSnapshotPayload }
  | { type: 'PROGRESS'; payload: WorkerSnapshotPayload }
  | { type: 'STATUS'; status: 'running' | 'paused' | 'stopped' | 'completed' | 'early_stopped' | 'error'; message?: string }
  | { type: 'CHECKPOINT'; label: string; epoch: number; metrics: EpochMetrics; modelState: SerializedModelState; boundaryGrid?: number[] }
  | { type: 'EVALUATION'; result: EvaluationResult }
  | { type: 'GRADIENT_REPORT'; report: GradientCheckReport }
  | { type: 'ERROR'; message: string; code?: string };

let model: NeuralNetwork | null = null;
let dataset: DatasetSplit | null = null;
let trainingConfig: TrainingConfig | null = null;
let running = false;
let loopTimer: ReturnType<typeof setTimeout> | null = null;
let lastProgressAt = 0;
let bestValLoss = Infinity;
let noImproveEpochs = 0;
let elapsedTotalMs = 0;
let activeRunStartedAt = 0;
let activeRunElapsedMs = 0;
let runEpochCounter = 0;
let targetMaxEpochs = 160;
let lastMetrics: EpochMetrics | null = null;

const DOMAIN = 4.6;

function computeBoundaryGrid(): { grid?: Float32Array; gridSize?: number } {
  if (!model || !dataset || dataset.stats.inputShape.length === 3 || dataset.config.customCsvData) {
    return {};
  }
  const gridSize = PERFORMANCE_LIMITS.boundaryGridSize2D;
  const task = model.graph.task;
  const numClasses = task === 'multiclass' ? Math.max(2, dataset.stats.outputDim) : 1;
  const grid = new Float32Array(gridSize * gridSize * numClasses);

  const inDim = dataset.stats.inputShape[0];
  const batchX = new Float64Array(gridSize * gridSize * inDim);
  for (let r = 0; r < gridSize; r++) {
    const x2 = DOMAIN - (r / (gridSize - 1)) * DOMAIN * 2;
    for (let c = 0; c < gridSize; c++) {
      const x1 = -DOMAIN + (c / (gridSize - 1)) * DOMAIN * 2;
      const vec = encodeQueryPoint2D(x1, x2, dataset.config, dataset.stats);
      batchX.set(vec, (r * gridSize + c) * inDim);
    }
  }

  const out = model.predictBatch(batchX, gridSize * gridSize);
  for (let i = 0; i < grid.length; i++) {
    grid[i] = out[i] ?? 0;
  }
  return { grid, gridSize };
}

function buildPayload(includeState = false, includeEval = false, checkpointLabel?: string): WorkerSnapshotPayload {
  const m = model!;
  const d = dataset!;
  const tc = trainingConfig!;
  const probe = d.train[0]?.features;
  const layers = m.inspectLayers(probe);
  const { grid, gridSize } = computeBoundaryGrid();
  const metrics =
    lastMetrics ?? {
      epoch: m.epoch,
      trainLoss: m.evaluateSplit(d.train, tc.loss).loss,
      valLoss: m.evaluateSplit(d.val.length > 0 ? d.val : d.test, tc.loss).loss,
      trainAcc: m.evaluateSplit(d.train, tc.loss).acc,
      valAcc: m.evaluateSplit(d.val.length > 0 ? d.val : d.test, tc.loss).acc,
      learningRate: tc.learningRate,
      gradNorm: 0,
      elapsedMs: 0,
      batchCount: 0,
    };

  const runMode = tc.runMode ?? 'epochs';
  const timeBudgetMs = Math.max(1000, (tc.timeLimitSeconds ?? 12) * 1000);
  const runRemainingMs =
    runMode === 'time' ? Math.max(0, timeBudgetMs - activeRunElapsedMs) : undefined;
  const epochsPerSec =
    activeRunElapsedMs > 40 ? (runEpochCounter / activeRunElapsedMs) * 1000 : 0;

  return {
    epoch: m.epoch,
    metrics,
    layers,
    boundaryGrid: grid,
    gridSize,
    numClasses: d.stats.task === 'multiclass' ? Math.max(2, d.stats.outputDim) : 2,
    task: d.stats.task,
    evaluation: includeEval ? evaluateModel(m, d, tc.loss, 'test') : undefined,
    modelState: includeState ? m.serialize() : undefined,
    elapsedTotalMs,
    activeRunElapsedMs,
    runRemainingMs,
    targetEpochs: runMode === 'epochs' ? targetMaxEpochs : undefined,
    epochsPerSec,
    checkpointLabel,
  };
}

function post(msg: WorkerOutboundMessage): void {
  self.postMessage(msg);
}

function clearLoop(): void {
  if (loopTimer !== null) {
    clearTimeout(loopTimer);
    loopTimer = null;
  }
}

function runTick(): void {
  if (!running || !model || !dataset || !trainingConfig) return;

  const { metrics, error } = model.trainEpoch(dataset, trainingConfig);
  elapsedTotalMs += metrics.elapsedMs;
  lastMetrics = metrics;

  if (error) {
    running = false;
    clearLoop();
    post({ type: 'ERROR', message: error.message, code: error.code });
    post({ type: 'STATUS', status: 'error', message: error.message });
    return;
  }

  const now = performance.now();
  activeRunElapsedMs = Math.max(0, now - activeRunStartedAt);
  runEpochCounter += 1;

  const runMode = trainingConfig.runMode ?? 'epochs';

  // Early stopping monitor (disabled in continuous mode so live runs only stop when the user pauses/stops)
  if (runMode !== 'continuous' && trainingConfig.earlyStoppingEnabled) {
    if (metrics.valLoss < bestValLoss - trainingConfig.earlyStoppingMinDelta) {
      bestValLoss = metrics.valLoss;
      noImproveEpochs = 0;
    } else {
      noImproveEpochs += 1;
    }
    if (noImproveEpochs >= trainingConfig.earlyStoppingPatience) {
      running = false;
      clearLoop();
      const payload = buildPayload(true, true);
      payload.earlyStopped = true;
      post({ type: 'PROGRESS', payload });
      post({
        type: 'STATUS',
        status: 'early_stopped',
        message: `Early stopped at epoch ${metrics.epoch} (no validation improvement for ${noImproveEpochs} epochs).`,
      });
      return;
    }
  }

  if (runMode === 'epochs' && model.epoch >= targetMaxEpochs) {
    running = false;
    clearLoop();
    const payload = buildPayload(true, true);
    payload.finished = true;
    post({ type: 'PROGRESS', payload });
    post({ type: 'STATUS', status: 'completed', message: `Completed ${model.epoch} epochs.` });
    return;
  }

  if (runMode === 'time') {
    const budgetMs = Math.max(1000, (trainingConfig.timeLimitSeconds ?? 12) * 1000);
    if (activeRunElapsedMs >= budgetMs) {
      running = false;
      clearLoop();
      const payload = buildPayload(true, true);
      payload.finished = true;
      post({ type: 'PROGRESS', payload });
      post({
        type: 'STATUS',
        status: 'completed',
        message: `Time limit reached (${(budgetMs / 1000).toFixed(1)}s · ${runEpochCounter} epochs trained).`,
      });
      return;
    }
  }

  const paceMs = Math.max(0, Math.min(250, trainingConfig.epochPaceMs ?? 0));
  if (
    paceMs > 0 ||
    now - lastProgressAt >= PERFORMANCE_LIMITS.workerProgressIntervalMs ||
    model.epoch <= 2
  ) {
    lastProgressAt = now;
    post({ type: 'PROGRESS', payload: buildPayload(false, false) });
  }

  loopTimer = setTimeout(runTick, paceMs);
}

self.onmessage = (event: MessageEvent<WorkerInboundMessage>) => {
  const msg = event.data;
  try {
    if (msg.type === 'INIT') {
      running = false;
      clearLoop();
      dataset = generateDataset(msg.datasetConfig);
      trainingConfig = {
        ...msg.trainingConfig,
        runMode: msg.trainingConfig.runMode ?? 'epochs',
        timeLimitSeconds: msg.trainingConfig.timeLimitSeconds ?? 12,
        epochPaceMs: msg.trainingConfig.epochPaceMs ?? 0,
      };
      model = new NeuralNetwork(msg.graph, msg.trainingConfig.seed);
      if (msg.restoreState) {
        model.deserialize(msg.restoreState);
      }
      bestValLoss = Infinity;
      noImproveEpochs = 0;
      elapsedTotalMs = 0;
      activeRunElapsedMs = 0;
      runEpochCounter = 0;
      lastMetrics = null;
      targetMaxEpochs = msg.trainingConfig.epochs;
      post({ type: 'READY', payload: buildPayload(true, true) });
      return;
    }

    if (msg.type === 'START') {
      if (!model || !dataset || !trainingConfig) return;
      const runMode = trainingConfig.runMode ?? 'epochs';
      if (runMode === 'epochs') {
        targetMaxEpochs = msg.maxEpochs ?? Math.max(1, trainingConfig.epochs);
        if (model.epoch >= targetMaxEpochs) {
          targetMaxEpochs = model.epoch + Math.max(1, trainingConfig.epochs);
        }
      }
      noImproveEpochs = 0;
      bestValLoss = lastMetrics ? lastMetrics.valLoss : Infinity;
      activeRunStartedAt = performance.now();
      activeRunElapsedMs = 0;
      runEpochCounter = 0;
      running = true;
      lastProgressAt = 0;
      post({
        type: 'STATUS',
        status: 'running',
        message:
          runMode === 'continuous'
            ? 'Streaming continuously until paused.'
            : runMode === 'time'
              ? `Running for ${(trainingConfig.timeLimitSeconds ?? 12).toFixed(0)}s budget.`
              : undefined,
      });
      clearLoop();
      loopTimer = setTimeout(runTick, 0);
      return;
    }

    if (msg.type === 'PAUSE') {
      running = false;
      clearLoop();
      if (model && dataset && trainingConfig) {
        post({ type: 'PROGRESS', payload: buildPayload(true, true) });
      }
      post({ type: 'STATUS', status: 'paused' });
      return;
    }

    if (msg.type === 'STOP') {
      running = false;
      clearLoop();
      if (model && dataset && trainingConfig) {
        post({ type: 'PROGRESS', payload: buildPayload(true, true) });
      }
      post({ type: 'STATUS', status: 'stopped' });
      return;
    }

    if (msg.type === 'STEP') {
      if (!model || !dataset || !trainingConfig) return;
      running = false;
      clearLoop();
      const { metrics, error } = model.trainEpoch(dataset, trainingConfig);
      elapsedTotalMs += metrics.elapsedMs;
      lastMetrics = metrics;
      if (error) {
        post({ type: 'ERROR', message: error.message, code: error.code });
        post({ type: 'STATUS', status: 'error', message: error.message });
        return;
      }
      post({ type: 'PROGRESS', payload: buildPayload(false, true) });
      post({ type: 'STATUS', status: 'paused' });
      return;
    }

    if (msg.type === 'RESET') {
      if (!model || !dataset || !trainingConfig) return;
      running = false;
      clearLoop();
      const seed = msg.seed ?? trainingConfig.seed;
      model.initializeWeights(seed);
      bestValLoss = Infinity;
      noImproveEpochs = 0;
      elapsedTotalMs = 0;
      activeRunStartedAt = 0;
      activeRunElapsedMs = 0;
      runEpochCounter = 0;
      targetMaxEpochs = Math.max(1, trainingConfig.epochs);
      lastMetrics = null;
      post({ type: 'READY', payload: buildPayload(true, true) });
      post({ type: 'STATUS', status: 'paused' });
      return;
    }

    if (msg.type === 'HOT_SWAP') {
      if (!model || !dataset || !trainingConfig) return;
      const wasRunning = running;
      running = false;
      clearLoop();
      if (msg.trainingConfig) {
        trainingConfig = {
          ...msg.trainingConfig,
          runMode: msg.trainingConfig.runMode ?? 'epochs',
          timeLimitSeconds: msg.trainingConfig.timeLimitSeconds ?? 12,
          epochPaceMs: msg.trainingConfig.epochPaceMs ?? 0,
        };
      }
      model.applyHotSwap(msg.graph, msg.preserveWeights, trainingConfig.seed);
      if (!msg.preserveWeights) {
        model.epoch = 0;
        elapsedTotalMs = 0;
        bestValLoss = Infinity;
        noImproveEpochs = 0;
        targetMaxEpochs = Math.max(1, trainingConfig.epochs);
      } else if ((trainingConfig.runMode ?? 'epochs') === 'epochs' && model.epoch >= targetMaxEpochs) {
        targetMaxEpochs = model.epoch + Math.max(1, trainingConfig.epochs);
      }
      lastMetrics = null;
      post({ type: 'READY', payload: buildPayload(true, true) });
      if (wasRunning) {
        activeRunStartedAt = performance.now();
        activeRunElapsedMs = 0;
        runEpochCounter = 0;
        noImproveEpochs = 0;
        running = true;
        post({ type: 'STATUS', status: 'running' });
        loopTimer = setTimeout(runTick, 0);
      }
      return;
    }

    if (msg.type === 'UPDATE_CONFIG') {
      const prevConfig = trainingConfig;
      const nextConfig: TrainingConfig = {
        ...msg.trainingConfig,
        runMode: msg.trainingConfig.runMode ?? 'epochs',
        timeLimitSeconds: msg.trainingConfig.timeLimitSeconds ?? 12,
        epochPaceMs: msg.trainingConfig.epochPaceMs ?? 0,
      };
      trainingConfig = nextConfig;
      const nextMode = nextConfig.runMode;
      const prevMode = prevConfig?.runMode ?? 'epochs';

      if (nextMode === 'time' && prevMode !== 'time') {
        activeRunStartedAt = performance.now();
        activeRunElapsedMs = 0;
        runEpochCounter = 0;
      }
      if (nextMode === 'epochs') {
        const userChangedEpochs = prevConfig && prevConfig.epochs !== nextConfig.epochs;
        if (userChangedEpochs || prevMode !== 'epochs') {
          if (running && model && model.epoch >= nextConfig.epochs) {
            targetMaxEpochs = model.epoch + Math.max(1, nextConfig.epochs);
          } else {
            targetMaxEpochs = Math.max(1, nextConfig.epochs);
          }
        }
      }
      if (nextMode === 'continuous') {
        noImproveEpochs = 0;
      }
      return;
    }

    if (msg.type === 'UPDATE_DATASET') {
      dataset = generateDataset(msg.datasetConfig);
      lastMetrics = null;
      if (model && trainingConfig) {
        post({ type: 'READY', payload: buildPayload(false, true) });
      }
      return;
    }

    if (msg.type === 'EVALUATE') {
      if (!model || !dataset || !trainingConfig) return;
      const result = evaluateModel(model, dataset, trainingConfig.loss, msg.split);
      post({ type: 'EVALUATION', result });
      return;
    }

    if (msg.type === 'GRADIENT_CHECK') {
      if (!model || !dataset || !trainingConfig) return;
      const report = runGradientCheck(model, dataset, trainingConfig.loss);
      post({ type: 'GRADIENT_REPORT', report });
      return;
    }

    if (msg.type === 'REQUEST_SNAPSHOT') {
      if (!model || !dataset || !trainingConfig) return;
      const p = buildPayload(true, false, msg.label);
      if (p.modelState) {
        post({
          type: 'CHECKPOINT',
          label: msg.label ?? `Epoch ${p.epoch}`,
          epoch: p.epoch,
          metrics: p.metrics,
          modelState: p.modelState,
          boundaryGrid: p.boundaryGrid ? Array.from(p.boundaryGrid) : undefined,
        });
      }
      return;
    }

    if (msg.type === 'RESTORE_STATE') {
      if (!model || !dataset || !trainingConfig) return;
      running = false;
      clearLoop();
      model.deserialize(msg.modelState);
      activeRunStartedAt = 0;
      activeRunElapsedMs = 0;
      runEpochCounter = 0;
      noImproveEpochs = 0;
      bestValLoss = Infinity;
      targetMaxEpochs = Math.max(model.epoch + 1, trainingConfig.epochs);
      lastMetrics = null;
      post({ type: 'READY', payload: buildPayload(true, true) });
      post({ type: 'STATUS', status: 'paused' });
    }
  } catch (err) {
    running = false;
    clearLoop();
    const message = err instanceof Error ? err.message : String(err);
    post({ type: 'ERROR', message });
    post({ type: 'STATUS', status: 'error', message });
  }
};
