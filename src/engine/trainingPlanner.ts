import type {
  DatasetConfig,
  DatasetPresetId,
  FeatureTransformId,
  ModelSummary,
  TrainingConfig,
  TrainingRunMode,
} from '../domain/types';

export interface TrainingScheduleEstimate {
  recommendedEpochs: number;
  recommendedTimeSeconds: number;
  recommendedBatchSize: number;
  estimatedMsPerEpoch: number;
  estimatedTotalMs: number;
  complexityTier: 'Fast' | 'Moderate' | 'Deep' | 'Intensive';
  rationale: string;
}

export interface ProjectTemplate {
  id: string;
  name: string;
  tag: string;
  description: string;
  presetId: string;
  datasetId: DatasetPresetId;
  features?: FeatureTransformId[];
  sampleCount?: number;
  noise?: number;
  trainingPatch: Partial<TrainingConfig>;
}

const DATASET_DIFFICULTY: Record<DatasetPresetId, number> = {
  linear: 0.55,
  moons: 0.9,
  xor: 1.0,
  circle: 1.0,
  gaussian: 1.15,
  regression_wave: 1.35,
  spatial_grid: 1.5,
  spiral: 2.0,
};

/**
 * Computes a realistic recommended training budget and wall-clock estimate
 * from synthetic dataset dimensions, noise, architecture FLOPs, and pacing.
 */
export function estimateTrainingSchedule(
  datasetConfig: DatasetConfig,
  summary: Pick<ModelSummary, 'totalParams' | 'totalFlops' | 'isSpatial'>,
  trainingConfig: Pick<TrainingConfig, 'epochs' | 'batchSize' | 'runMode' | 'timeLimitSeconds' | 'epochPaceMs'>
): TrainingScheduleEstimate {
  const trainSamples = Math.max(20, Math.round(datasetConfig.sampleCount * datasetConfig.trainRatio));
  const difficulty = datasetConfig.customCsvData ? 1.3 : (DATASET_DIFFICULTY[datasetConfig.id] ?? 1.0);
  const noiseFactor = 1 + Math.min(0.6, datasetConfig.noise * 1.4);
  const paramFactor = Math.min(1.6, 0.75 + Math.log10(Math.max(10, summary.totalParams)) * 0.25);

  const recommendedEpochs = Math.min(
    800,
    Math.max(40, Math.round((110 * difficulty * noiseFactor * paramFactor) / 10) * 10)
  );

  // Estimate per-epoch compute cost in the CPU Float64Array Web Worker (ms)
  const effectiveFlops = Math.max(40, summary.totalFlops);
  const spatialOverhead = summary.isSpatial ? 3.2 : 1.0;
  const baseComputeMs =
    ((trainSamples * effectiveFlops) / 95000) * spatialOverhead +
    (trainSamples / Math.max(4, trainingConfig.batchSize)) * 0.045 +
    0.45;
  const estimatedMsPerEpoch = Math.max(0.5, baseComputeMs + (trainingConfig.epochPaceMs ?? 0));

  const targetEpochs =
    trainingConfig.runMode === 'epochs' ? Math.max(1, trainingConfig.epochs) : recommendedEpochs;
  const estimatedTotalMs =
    trainingConfig.runMode === 'time'
      ? Math.max(1000, (trainingConfig.timeLimitSeconds || 12) * 1000)
      : targetEpochs * estimatedMsPerEpoch;

  const recommendedTimeSeconds = Math.min(
    180,
    Math.max(5, Math.ceil((recommendedEpochs * baseComputeMs) / 1000) + 4)
  );

  const recommendedBatchSize =
    trainSamples >= 400 ? 32 : trainSamples >= 160 ? 24 : 12;

  const complexityTier: TrainingScheduleEstimate['complexityTier'] =
    summary.isSpatial || summary.totalParams > 450 || difficulty >= 1.8
      ? 'Intensive'
      : summary.totalParams > 180 || difficulty >= 1.3
        ? 'Deep'
        : summary.totalParams > 60 || difficulty >= 1.0
          ? 'Moderate'
          : 'Fast';

  const sourceLabel = datasetConfig.customCsvData
    ? 'uploaded CSV dataset'
    : `${datasetConfig.id.replace(/_/g, ' ')} synthetic data`;

  const rationale = `${complexityTier} run for ${trainSamples} train samples on ${sourceLabel} (${summary.totalParams.toLocaleString()} params, noise ${datasetConfig.noise.toFixed(2)}).`;

  return {
    recommendedEpochs,
    recommendedTimeSeconds,
    recommendedBatchSize,
    estimatedMsPerEpoch,
    estimatedTotalMs,
    complexityTier,
    rationale,
  };
}

export function formatDurationEstimate(ms: number): string {
  if (!Number.isFinite(ms) || ms <= 0) return '0.0s';
  if (ms < 1000) return `${Math.round(ms)}ms`;
  const sec = ms / 1000;
  if (sec < 60) return `${sec.toFixed(1)}s`;
  const mins = Math.floor(sec / 60);
  const rem = Math.round(sec % 60);
  return `${mins}m ${rem}s`;
}

export const RUN_MODE_LABELS: Record<TrainingRunMode, string> = {
  epochs: 'Epochs',
  continuous: 'Continuous ∞',
  time: 'Time Limit',
};

export const PROJECT_TEMPLATES: ProjectTemplate[] = [
  {
    id: 'spiral_continuous',
    name: 'Continuous Spiral Sandbox',
    tag: 'Continuous ∞',
    description: 'Deep BatchNorm + Tanh net streaming live without an epoch cap so you watch spiral boundaries evolve smoothly.',
    presetId: 'deep_spiral',
    datasetId: 'spiral',
    sampleCount: 320,
    noise: 0.12,
    trainingPatch: {
      runMode: 'continuous',
      epochPaceMs: 20,
      optimizer: 'adam',
      learningRate: 0.025,
      batchSize: 24,
      lrSchedule: 'constant',
      earlyStoppingEnabled: false,
    },
  },
  {
    id: 'xor_timed',
    name: 'Timed XOR Benchmark',
    tag: '10s Budget',
    description: 'Runs Regularized ReLU + Dropout for a fixed 10-second wall-clock budget to measure convergence speed.',
    presetId: 'regularized_relu',
    datasetId: 'xor',
    sampleCount: 280,
    noise: 0.12,
    trainingPatch: {
      runMode: 'time',
      timeLimitSeconds: 10,
      epochPaceMs: 0,
      optimizer: 'adam',
      learningRate: 0.03,
      batchSize: 20,
    },
  },
  {
    id: 'circles_fast',
    name: 'Fast Radial Classifier',
    tag: '120 Epochs',
    description: 'Compact MLP calibrated for rapid convergence on concentric circles with cosine learning-rate decay.',
    presetId: 'compact_mlp',
    datasetId: 'circle',
    sampleCount: 280,
    noise: 0.08,
    trainingPatch: {
      runMode: 'epochs',
      epochs: 120,
      epochPaceMs: 0,
      optimizer: 'adam',
      learningRate: 0.03,
      lrSchedule: 'cosine',
    },
  },
  {
    id: 'convnet_spatial',
    name: '2D ConvNet Pattern Lab',
    tag: 'Spatial CNN',
    description: 'Real Conv2D + MaxPool pipeline trained on 6×6 synthetic stripe vs cross patches with tuned batch updates.',
    presetId: 'spatial_convnet',
    datasetId: 'spatial_grid',
    sampleCount: 240,
    noise: 0.12,
    trainingPatch: {
      runMode: 'epochs',
      epochs: 90,
      epochPaceMs: 0,
      optimizer: 'adam',
      learningRate: 0.015,
      batchSize: 16,
    },
  },
  {
    id: 'wave_regression',
    name: 'Nonlinear Surface Fit',
    tag: 'Regression',
    description: 'Continuous wave regression using MSE loss and Momentum/Adam calibration over sinusoidal basis terms.',
    presetId: 'compact_mlp',
    datasetId: 'regression_wave',
    features: ['x1', 'x2', 'sin_x1', 'sin_x2'],
    sampleCount: 260,
    noise: 0.06,
    trainingPatch: {
      runMode: 'epochs',
      epochs: 220,
      epochPaceMs: 0,
      optimizer: 'adam',
      learningRate: 0.025,
      loss: 'mse',
    },
  },
];
