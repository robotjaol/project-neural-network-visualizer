export type TensorShape = number[];

export type LayerType =
  | 'input'
  | 'dense'
  | 'activation'
  | 'dropout'
  | 'batchnorm'
  | 'conv2d'
  | 'maxpool2d'
  | 'avgpool2d'
  | 'flatten'
  | 'output';

export type ActivationType =
  | 'relu'
  | 'leaky_relu'
  | 'sigmoid'
  | 'tanh'
  | 'softmax'
  | 'linear';

export type LossType =
  | 'mse'
  | 'binary_crossentropy'
  | 'categorical_crossentropy';

export type OptimizerType = 'sgd' | 'momentum' | 'rmsprop' | 'adam';

export type InitType = 'xavier' | 'he' | 'normal' | 'uniform' | 'zeros';

export type RegularizationType = 'none' | 'l1' | 'l2';

export type LRScheduleType = 'constant' | 'step' | 'exponential' | 'cosine';

export type TaskType = 'binary' | 'multiclass' | 'regression';

export type NormalizationType = 'none' | 'zscore' | 'minmax';

export type DatasetPresetId =
  | 'circle'
  | 'xor'
  | 'spiral'
  | 'gaussian'
  | 'moons'
  | 'linear'
  | 'regression_wave'
  | 'spatial_grid';

export type FeatureTransformId =
  | 'x1'
  | 'x2'
  | 'x1_sq'
  | 'x2_sq'
  | 'x1_x2'
  | 'sin_x1'
  | 'sin_x2';

export type WorkspaceId =
  | 'playground'
  | 'architecture'
  | 'datasets'
  | 'training'
  | 'weights'
  | 'experiments'
  | 'docs';

export type SidebarTabId = 'model' | 'data' | 'training' | 'evaluation' | 'diagnostics';

export interface LayerParams {
  // Input
  inputShape?: TensorShape;
  // Dense / Output
  units?: number;
  activation?: ActivationType;
  useBias?: boolean;
  initializer?: InitType;
  l1?: number;
  l2?: number;
  // Leaky ReLU
  alpha?: number;
  // Dropout
  rate?: number;
  // BatchNorm
  momentum?: number;
  epsilon?: number;
  // Conv2D
  filters?: number;
  kernelSize?: number;
  stride?: number;
  padding?: 'valid' | 'same';
  // Pool2D
  poolSize?: number;
  // Metadata
  label?: string;
}

export interface LayerNode {
  id: string;
  name: string;
  type: LayerType;
  params: LayerParams;
  position: { x: number; y: number };
  // Computed by graph shape inference
  inputShape?: TensorShape;
  outputShape?: TensorShape;
  paramCount?: number;
  flops?: number;
  error?: string;
}

export interface GraphEdge {
  id: string;
  source: string;
  target: string;
}

export interface ComputationalGraph {
  id: string;
  name: string;
  description?: string;
  schemaVersion: number;
  nodes: LayerNode[];
  edges: GraphEdge[];
  task: TaskType;
  createdAt: string;
  updatedAt: string;
}

export interface ValidationIssue {
  severity: 'error' | 'warning';
  nodeId?: string;
  edgeId?: string;
  code: string;
  message: string;
  suggestion?: string;
}

export interface ModelSummary {
  isValid: boolean;
  orderedNodeIds: string[];
  totalParams: number;
  trainableParams: number;
  nonTrainableParams: number;
  totalFlops: number;
  estimatedMemoryBytes: number;
  issues: ValidationIssue[];
  inputShape: TensorShape;
  outputShape: TensorShape;
  task: TaskType;
  isSpatial: boolean;
}

export type HotSwapSeverity = 'safe_hot_swap' | 'partial_preserve' | 'requires_reinit';

export interface HotSwapImpact {
  severity: HotSwapSeverity;
  preservedLayerIds: string[];
  reinitializedLayerIds: string[];
  removedLayerIds: string[];
  reasons: string[];
  recommendation: string;
  canPreserveWeights: boolean;
}

export interface DatasetConfig {
  id: DatasetPresetId;
  name: string;
  sampleCount: number;
  noise: number;
  numClasses: number;
  trainRatio: number;
  valRatio: number;
  seed: number;
  normalization: NormalizationType;
  features: FeatureTransformId[];
  classBalance?: number;
  spatialSize?: number; // For spatial_grid Conv2D preset
  customCsvData?: {
    headers: string[];
    rows: number[][];
    task: TaskType;
  };
}

export interface SamplePoint {
  rawX: number[]; // Original coordinates (e.g. [x1, x2] or flattened 2D image)
  features: Float64Array; // Transformed & normalized model input
  label: number; // Class index (0..K-1) or continuous target for regression
  target: Float64Array; // Encoded target vector (one-hot, scalar, etc.)
  split: 'train' | 'val' | 'test';
  spatialShape?: TensorShape;
}

export interface DatasetStats {
  featureMeans: number[];
  featureStds: number[];
  featureMins: number[];
  featureMaxs: number[];
  classCounts: number[];
  trainCount: number;
  valCount: number;
  testCount: number;
  inputShape: TensorShape;
  outputDim: number;
  task: TaskType;
}

export interface DatasetSplit {
  train: SamplePoint[];
  val: SamplePoint[];
  test: SamplePoint[];
  all: SamplePoint[];
  stats: DatasetStats;
  config: DatasetConfig;
}

export type TrainingRunMode = 'epochs' | 'continuous' | 'time';

export interface TrainingConfig {
  optimizer: OptimizerType;
  learningRate: number;
  beta1: number;
  beta2: number;
  momentum: number;
  rmsDecay: number;
  batchSize: number;
  epochs: number;
  runMode: TrainingRunMode;
  timeLimitSeconds: number;
  epochPaceMs: number;
  loss: LossType;
  regularization: RegularizationType;
  regularizationRate: number;
  lrSchedule: LRScheduleType;
  lrDecayRate: number;
  lrDecaySteps: number;
  earlyStoppingEnabled: boolean;
  earlyStoppingPatience: number;
  earlyStoppingMinDelta: number;
  gradientClipNorm: number;
  seed: number;
  shuffleEachEpoch: boolean;
}

export interface EpochMetrics {
  epoch: number;
  trainLoss: number;
  valLoss: number;
  trainAcc: number; // 0..1 for classification, R² clamped for regression
  valAcc: number;
  learningRate: number;
  gradNorm: number;
  elapsedMs: number;
  batchCount: number;
}

export type TrainingStatus =
  | 'idle'
  | 'running'
  | 'paused'
  | 'completed'
  | 'stopped'
  | 'early_stopped'
  | 'error';

export interface LayerInspectionData {
  id: string;
  name: string;
  type: LayerType;
  inputShape: TensorShape;
  outputShape: TensorShape;
  weights?: number[][]; // 2D view for dense or flattened filter preview
  weightShape?: number[];
  biases?: number[];
  gradients?: number[][];
  biasGradients?: number[];
  lastActivations?: number[]; // Sample activation mean across batch/probe
  gradMeanAbs?: number;
  gradMaxAbs?: number;
  weightMean?: number;
  weightStd?: number;
  deadNeuronRatio?: number;
  spatialFilters?: number[][][][]; // [outC][inC][kH][kW]
  spatialActivations?: number[][][]; // [H][W][C] for sample probe
}

export interface SerializedLayerState {
  layerId: string;
  type: LayerType;
  arrays: Record<string, number[]>;
  shapes: Record<string, number[]>;
}

export interface SerializedModelState {
  schemaVersion: number;
  graphId: string;
  step: number;
  epoch: number;
  layers: SerializedLayerState[];
  optimizerState?: Record<string, number[]>;
}

export interface TrainingCheckpoint {
  id: string;
  label: string;
  epoch: number;
  createdAt: string;
  metrics: EpochMetrics;
  modelState: SerializedModelState;
  boundaryGrid?: number[];
}

export interface ReplayFrame {
  epoch: number;
  metrics: EpochMetrics;
  boundaryGrid: Float32Array;
  gridSize: number;
}

export interface ConfusionMatrixResult {
  labels: string[];
  matrix: number[][]; // [actual][predicted]
  perClass: {
    label: string;
    precision: number;
    recall: number;
    f1: number;
    support: number;
  }[];
  accuracy: number;
  macroPrecision: number;
  macroRecall: number;
  macroF1: number;
}

export interface RegressionMetricsResult {
  mse: number;
  rmse: number;
  mae: number;
  r2: number;
}

export interface PredictionRecord {
  index: number;
  rawX: number[];
  actual: number;
  predicted: number;
  probabilities?: number[];
  error: number;
  correct: boolean;
  split: 'train' | 'val' | 'test';
}

export interface EvaluationResult {
  task: TaskType;
  split: 'train' | 'val' | 'test';
  sampleCount: number;
  loss: number;
  confusion?: ConfusionMatrixResult;
  regression?: RegressionMetricsResult;
  predictions: PredictionRecord[];
  trainVsValGap: {
    trainLoss: number;
    valLoss: number;
    trainMetric: number;
    valMetric: number;
    diagnosis: 'well_fit' | 'overfitting' | 'underfitting' | 'insufficient_data';
    summary: string;
  };
}

export interface GradientCheckEntry {
  layerId: string;
  layerName: string;
  paramName: string;
  index: string;
  analytic: number;
  numeric: number;
  absError: number;
  relError: number;
  passed: boolean;
}

export interface GradientCheckReport {
  timestamp: string;
  epsilon: number;
  tolerance: number;
  totalChecked: number;
  passedCount: number;
  maxRelError: number;
  allPassed: boolean;
  entries: GradientCheckEntry[];
}

export interface ExperimentRecord {
  id: string;
  name: string;
  notes: string;
  tags: string[];
  createdAt: string;
  parentId?: string;
  graph: ComputationalGraph;
  datasetConfig: DatasetConfig;
  trainingConfig: TrainingConfig;
  history: EpochMetrics[];
  finalMetrics: EpochMetrics | null;
  evaluation?: EvaluationResult;
  modelState?: SerializedModelState;
  schemaVersion: number;
}

export interface SelectionTarget {
  kind: 'none' | 'layer' | 'neuron' | 'connection';
  layerId?: string;
  neuronIndex?: number;
  sourceLayerId?: string;
  sourceNeuronIndex?: number;
  targetLayerId?: string;
  targetNeuronIndex?: number;
}

export interface BoundaryGridPayload {
  grid: Float32Array;
  gridSize: number;
  minVal: number;
  maxVal: number;
  task: TaskType;
  numClasses: number;
  domain: [number, number];
}
