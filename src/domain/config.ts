import type {
  DatasetConfig,
  FeatureTransformId,
  TrainingConfig,
  DatasetPresetId,
} from './types';

export const SCHEMA_VERSION = 2;

export const PERFORMANCE_LIMITS = {
  maxSamples: 1200,
  minSamples: 40,
  maxLayers: 16,
  maxDenseUnits: 64,
  minDenseUnits: 1,
  maxConvFilters: 16,
  maxEpochs: 1000,
  boundaryGridSize2D: 48,
  maxReplayFrames: 120,
  finiteDiffEpsilon: 1e-5,
  finiteDiffTolerance: 1e-4,
  workerProgressIntervalMs: 65,
  maxStorageExperiments: 40,
} as const;

export const CLASS_COLORS = [
  '#D97706', // Amber (Class 0)
  '#2563EB', // Cobalt (Class 1)
  '#059669', // Emerald (Class 2)
  '#DC2626', // Crimson (Class 3)
] as const;

export const CLASS_COLORS_DARK = [
  '#F59E0B',
  '#60A5FA',
  '#34D399',
  '#F87171',
] as const;

export const EXPERIMENT_CURVE_COLORS = [
  '#2563EB',
  '#D97706',
  '#059669',
  '#DC2626',
  '#7C3AED',
  '#0891B2',
] as const;

export const FEATURE_TRANSFORM_META: Record<
  FeatureTransformId,
  { label: string; symbol: string; description: string; compute: (x1: number, x2: number) => number }
> = {
  x1: {
    label: 'X1',
    symbol: 'x₁',
    description: 'Primary horizontal coordinate',
    compute: (x1) => x1,
  },
  x2: {
    label: 'X2',
    symbol: 'x₂',
    description: 'Primary vertical coordinate',
    compute: (_x1, x2) => x2,
  },
  x1_sq: {
    label: 'X1²',
    symbol: 'x₁²',
    description: 'Quadratic horizontal term for radial boundaries',
    compute: (x1) => x1 * x1,
  },
  x2_sq: {
    label: 'X2²',
    symbol: 'x₂²',
    description: 'Quadratic vertical term for radial boundaries',
    compute: (_x1, x2) => x2 * x2,
  },
  x1_x2: {
    label: 'X1·X2',
    symbol: 'x₁x₂',
    description: 'Cross-product interaction term (solves XOR linearly)',
    compute: (x1, x2) => x1 * x2,
  },
  sin_x1: {
    label: 'sin(X1)',
    symbol: 'sin(x₁)',
    description: 'Periodic horizontal basis feature',
    compute: (x1) => Math.sin(x1 * Math.PI * 0.5),
  },
  sin_x2: {
    label: 'sin(X2)',
    symbol: 'sin(x₂)',
    description: 'Periodic vertical basis feature',
    compute: (_x1, x2) => Math.sin(x2 * Math.PI * 0.5),
  },
};

export const DATASET_PRESET_META: Record<
  DatasetPresetId,
  {
    name: string;
    shortDesc: string;
    task: 'binary' | 'multiclass' | 'regression';
    supportsClasses: boolean;
    isSpatial: boolean;
    defaultNoise: number;
    defaultSamples: number;
    recommendedLoss: 'mse' | 'binary_crossentropy' | 'categorical_crossentropy';
  }
> = {
  spiral: {
    name: 'Spirals',
    shortDesc: 'Intertwined nonlinear arms requiring deep representations',
    task: 'binary',
    supportsClasses: true,
    isSpatial: false,
    defaultNoise: 0.12,
    defaultSamples: 320,
    recommendedLoss: 'binary_crossentropy',
  },
  circle: {
    name: 'Concentric Circles',
    shortDesc: 'Radial inner vs outer ring classification',
    task: 'binary',
    supportsClasses: false,
    isSpatial: false,
    defaultNoise: 0.08,
    defaultSamples: 280,
    recommendedLoss: 'binary_crossentropy',
  },
  xor: {
    name: 'XOR Quadrants',
    shortDesc: 'Classic non-linearly separable four-quadrant problem',
    task: 'binary',
    supportsClasses: false,
    isSpatial: false,
    defaultNoise: 0.1,
    defaultSamples: 280,
    recommendedLoss: 'binary_crossentropy',
  },
  gaussian: {
    name: 'Gaussian Clusters',
    shortDesc: 'Configurable 2–4 isotropic normal clusters',
    task: 'multiclass',
    supportsClasses: true,
    isSpatial: false,
    defaultNoise: 0.18,
    defaultSamples: 300,
    recommendedLoss: 'categorical_crossentropy',
  },
  moons: {
    name: 'Half Moons',
    shortDesc: 'Two interleaving crescent manifolds',
    task: 'binary',
    supportsClasses: false,
    isSpatial: false,
    defaultNoise: 0.1,
    defaultSamples: 280,
    recommendedLoss: 'binary_crossentropy',
  },
  linear: {
    name: 'Linearly Separable',
    shortDesc: 'Clean hyperplane benchmark for baseline convergence',
    task: 'binary',
    supportsClasses: false,
    isSpatial: false,
    defaultNoise: 0.12,
    defaultSamples: 240,
    recommendedLoss: 'binary_crossentropy',
  },
  regression_wave: {
    name: 'Nonlinear Surface',
    shortDesc: 'Continuous sinusoidal wave regression target',
    task: 'regression',
    supportsClasses: false,
    isSpatial: false,
    defaultNoise: 0.06,
    defaultSamples: 260,
    recommendedLoss: 'mse',
  },
  spatial_grid: {
    name: '2D Pattern Grid',
    shortDesc: '6×6 image patches (stripes vs cross) for Conv2D experiments',
    task: 'binary',
    supportsClasses: false,
    isSpatial: true,
    defaultNoise: 0.12,
    defaultSamples: 240,
    recommendedLoss: 'binary_crossentropy',
  },
};

export const DEFAULT_DATASET_CONFIG: DatasetConfig = {
  id: 'circle',
  name: 'Concentric Circles',
  sampleCount: 280,
  noise: 0.08,
  numClasses: 2,
  trainRatio: 0.7,
  valRatio: 0.15,
  seed: 42,
  normalization: 'none',
  features: ['x1', 'x2'],
  classBalance: 0.5,
  spatialSize: 6,
};

export const DEFAULT_TRAINING_CONFIG: TrainingConfig = {
  optimizer: 'adam',
  learningRate: 0.03,
  beta1: 0.9,
  beta2: 0.999,
  momentum: 0.9,
  rmsDecay: 0.9,
  batchSize: 24,
  epochs: 160,
  runMode: 'continuous',
  timeLimitSeconds: 12,
  epochPaceMs: 10,
  loss: 'binary_crossentropy',
  regularization: 'none',
  regularizationRate: 0.001,
  lrSchedule: 'constant',
  lrDecayRate: 0.96,
  lrDecaySteps: 40,
  earlyStoppingEnabled: false,
  earlyStoppingPatience: 25,
  earlyStoppingMinDelta: 0.0005,
  gradientClipNorm: 5.0,
  seed: 42,
  shuffleEachEpoch: true,
};
