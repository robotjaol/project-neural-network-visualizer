import type {
  DatasetSplit,
  GradientCheckEntry,
  GradientCheckReport,
  LossType,
} from '../domain/types';
import { PERFORMANCE_LIMITS } from '../domain/config';
import { NeuralNetwork } from './model';
import { shapeSize } from './tensor';

/**
 * Verifies analytical backpropagation gradients against central finite differences:
 *   g_num ≈ (L(θ + ε) - L(θ - ε)) / (2ε)
 */
export function runGradientCheck(
  model: NeuralNetwork,
  dataset: DatasetSplit,
  lossType: LossType,
  options?: { epsilon?: number; tolerance?: number; maxParamsPerLayer?: number }
): GradientCheckReport {
  const epsilon = options?.epsilon ?? PERFORMANCE_LIMITS.finiteDiffEpsilon;
  const tolerance = options?.tolerance ?? PERFORMANCE_LIMITS.finiteDiffTolerance;
  const maxPerLayer = options?.maxParamsPerLayer ?? 8;

  const samples = dataset.train.slice(0, Math.min(8, dataset.train.length));
  const batchSize = samples.length;
  const inDim = shapeSize(model.summary.inputShape);
  const outDim = shapeSize(model.summary.outputShape);

  const batchX = new Float64Array(batchSize * inDim);
  const batchY = new Float64Array(batchSize * outDim);
  for (let n = 0; n < batchSize; n++) {
    batchX.set(samples[n].features.subarray(0, inDim), n * inDim);
    batchY.set(samples[n].target.subarray(0, outDim), n * outDim);
  }

  // Clone network state cleanly so checking never mutates running statistics or live weights
  const clone = new NeuralNetwork(model.graph, 123);
  clone.deserialize(model.serialize());

  // Disable dropout randomness during numerical check by temporarily forcing rate 0
  const savedDropoutRates = clone.layerStates.map((s) => s.params.rate);
  clone.layerStates.forEach((s) => {
    if (s.type === 'dropout') s.params.rate = 0;
  });

  // Preserve running stats across perturbation evaluations
  const savedRunning = clone.layerStates.map((s) => ({
    mean: s.arrays.runningMean ? s.arrays.runningMean.slice() : undefined,
    var: s.arrays.runningVar ? s.arrays.runningVar.slice() : undefined,
  }));

  const restoreRunning = () => {
    clone.layerStates.forEach((s, idx) => {
      if (savedRunning[idx].mean && s.arrays.runningMean) s.arrays.runningMean.set(savedRunning[idx].mean!);
      if (savedRunning[idx].var && s.arrays.runningVar) s.arrays.runningVar.set(savedRunning[idx].var!);
    });
  };

  // Analytic pass
  const { gradOut } = clone.computeLossAndGrad(batchX, batchY, batchSize, lossType, true);
  clone.backwardBatch(gradOut, batchSize);
  restoreRunning();

  const nodeMap = new Map(clone.graph.nodes.map((n) => [n.id, n]));
  const entries: GradientCheckEntry[] = [];
  let maxRelError = 0;
  let passedCount = 0;

  for (const state of clone.layerStates) {
    const layerName = nodeMap.get(state.layerId)?.name ?? state.type;
    for (const [paramKey, gradArr] of Object.entries(state.grads)) {
      const paramArr = state.arrays[paramKey];
      if (!paramArr || paramArr.length === 0) continue;
      const step = Math.max(1, Math.floor(paramArr.length / maxPerLayer));
      let checked = 0;
      for (let i = 0; i < paramArr.length && checked < maxPerLayer; i += step) {
        checked++;
        const orig = paramArr[i];
        const analytic = gradArr[i];

        paramArr[i] = orig + epsilon;
        const lossPlus = clone.computeLossAndGrad(batchX, batchY, batchSize, lossType, true).loss;
        restoreRunning();

        paramArr[i] = orig - epsilon;
        const lossMinus = clone.computeLossAndGrad(batchX, batchY, batchSize, lossType, true).loss;
        restoreRunning();

        paramArr[i] = orig;

        const numeric = (lossPlus - lossMinus) / (2 * epsilon);
        const absError = Math.abs(analytic - numeric);
        const denom = Math.max(1e-7, Math.abs(analytic) + Math.abs(numeric));
        const relError = absError / denom;
        const passed = absError < 1e-6 || relError <= tolerance;

        if (passed) passedCount++;
        if (relError > maxRelError) maxRelError = relError;

        entries.push({
          layerId: state.layerId,
          layerName,
          paramName: paramKey,
          index: `[${i}]`,
          analytic,
          numeric,
          absError,
          relError,
          passed,
        });
      }
    }
  }

  // Restore dropout params
  clone.layerStates.forEach((s, idx) => {
    if (s.type === 'dropout') s.params.rate = savedDropoutRates[idx];
  });

  return {
    timestamp: new Date().toISOString(),
    epsilon,
    tolerance,
    totalChecked: entries.length,
    passedCount,
    maxRelError,
    allPassed: passedCount === entries.length && entries.length > 0,
    entries,
  };
}
