import test from 'node:test';
import assert from 'node:assert/strict';
import { SeededRandom } from './prng';
import { ACTIVATIONS } from './activations';
import { LOSSES } from './losses';
import { computeScheduledLearningRate } from './optimizers';
import { analyzeArchitectureChange, validateAndInferGraph } from './graph';
import { ARCHITECTURE_PRESETS } from './sampleArchitectures';
import { NeuralNetwork } from './model';
import { runGradientCheck } from './gradientCheck';
import { evaluateModel } from './evaluation';
import { generateKerasCode } from './exporter';
import { estimateTrainingSchedule, formatDurationEstimate, PROJECT_TEMPLATES } from './trainingPlanner';
import { DATASET_PRESET_META, DEFAULT_DATASET_CONFIG, DEFAULT_TRAINING_CONFIG } from '../domain/config';
import { generateDataset, parseCsvDataset } from '../datasets/generators';
import type { OptimizerType } from '../domain/types';

test('SeededRandom is deterministic for identical seeds', () => {
  const a = new SeededRandom(12345);
  const b = new SeededRandom(12345);
  for (let i = 0; i < 20; i++) {
    assert.equal(a.next(), b.next());
    assert.equal(a.gaussian(), b.gaussian());
  }
});

test('All activations match analytical derivatives via finite differences', () => {
  const eps = 1e-6;
  const x = Float64Array.from([-1.2, -0.3, 0.4, 1.1]);
  const gradOut = Float64Array.from([0.5, -0.8, 1.2, 0.3]);

  for (const [name, spec] of Object.entries(ACTIVATIONS)) {
    const out = new Float64Array(x.length);
    const gradIn = new Float64Array(x.length);
    spec.forward(x, out, 0.05);
    spec.backward(x, out, gradOut, gradIn, 0.05);

    for (let i = 0; i < x.length; i++) {
      const xp = x.slice();
      const xm = x.slice();
      xp[i] += eps;
      xm[i] -= eps;
      const op = new Float64Array(x.length);
      const om = new Float64Array(x.length);
      spec.forward(xp, op, 0.05);
      spec.forward(xm, om, 0.05);
      let numDot = 0;
      for (let j = 0; j < x.length; j++) {
        numDot += ((op[j] - om[j]) / (2 * eps)) * gradOut[j];
      }
      assert.ok(
        Math.abs(gradIn[i] - numDot) < 1e-5,
        `Activation ${name} idx ${i}: analytic=${gradIn[i]} numeric=${numDot}`
      );
    }
  }
});

test('Loss functions match finite-difference gradients', () => {
  const eps = 1e-6;
  const pred = Float64Array.from([0.2, 0.75, 0.05]);
  const target = Float64Array.from([0, 1, 0]);
  const cases = ['mse', 'binary_crossentropy', 'categorical_crossentropy'] as const;

  for (const lossId of cases) {
    const spec = LOSSES[lossId];
    const g = new Float64Array(pred.length);
    spec.gradient(pred, target, g);
    for (let i = 0; i < pred.length; i++) {
      const pp = pred.slice();
      const pm = pred.slice();
      pp[i] += eps;
      pm[i] -= eps;
      const num = (spec.compute(pp, target) - spec.compute(pm, target)) / (2 * eps);
      assert.ok(
        Math.abs(g[i] - num) < 1e-5,
        `Loss ${lossId} idx ${i}: analytic=${g[i]} numeric=${num}`
      );
    }
  }
});

test('Shape inference validates MLP and Conv2D spatial graphs accurately', () => {
  const mlp = ARCHITECTURE_PRESETS[0].build([2], 1, 'binary');
  const mlpRes = validateAndInferGraph(mlp);
  assert.equal(mlpRes.summary.isValid, true);
  assert.equal(mlpRes.summary.totalParams, 2 * 6 + 6 + 6 * 4 + 4 + 4 * 1 + 1);

  const conv = ARCHITECTURE_PRESETS.find((p) => p.id === 'spatial_convnet')!.build([6, 6, 1], 1, 'binary');
  const convRes = validateAndInferGraph(conv);
  assert.equal(convRes.summary.isValid, true);
  assert.equal(convRes.summary.isSpatial, true);
  const flatNode = convRes.graph.nodes.find((n) => n.type === 'flatten')!;
  assert.deepEqual(flatNode.outputShape, [3 * 3 * 4]);
});

test('Graph validation rejects Conv2D receiving 1D vector input', () => {
  const bad = ARCHITECTURE_PRESETS.find((p) => p.id === 'spatial_convnet')!.build([6, 6, 1], 1, 'binary');
  bad.nodes[0].params.inputShape = [2];
  const res = validateAndInferGraph(bad);
  assert.equal(res.summary.isValid, false);
  assert.ok(res.summary.issues.some((i) => i.code === 'SHAPE_MISMATCH'));
});

test('Finite-difference gradient check passes for MLP + BatchNorm', () => {
  const ds = generateDataset({ ...DEFAULT_DATASET_CONFIG, id: 'xor', sampleCount: 60, seed: 7 });
  const graph = ARCHITECTURE_PRESETS.find((p) => p.id === 'deep_spiral')!.build([2], 1, 'binary');
  const model = new NeuralNetwork(graph, 7);
  const report = runGradientCheck(model, ds, 'binary_crossentropy', { maxParamsPerLayer: 6 });
  assert.ok(report.totalChecked > 15);
  assert.equal(report.allPassed, true, `Max rel err: ${report.maxRelError}`);
});

test('Finite-difference gradient check passes for Conv2D + AvgPool2D + Flatten', () => {
  const ds = generateDataset({ ...DEFAULT_DATASET_CONFIG, id: 'spatial_grid', sampleCount: 40, seed: 9 });
  const graph = ARCHITECTURE_PRESETS.find((p) => p.id === 'spatial_convnet')!.build([6, 6, 1], 1, 'binary');
  graph.nodes.find((n) => n.type === 'maxpool2d')!.type = 'avgpool2d';
  // Use smooth tanh for exact central finite-difference check (ReLU has a non-differentiable kink at 0 on zero-valued pixels)
  graph.nodes.find((n) => n.type === 'conv2d')!.params.activation = 'tanh';
  graph.nodes.find((n) => n.type === 'dense')!.params.activation = 'tanh';
  const model = new NeuralNetwork(graph, 9);
  const report = runGradientCheck(model, ds, 'binary_crossentropy', { maxParamsPerLayer: 5 });
  assert.ok(report.totalChecked > 10);
  assert.equal(report.allPassed, true, `Max rel err: ${report.maxRelError}`);
  assert.ok(report.maxRelError < 1e-5);
});

test('Conv2D + MaxPool2D + ReLU trains and classifies 2D Pattern Grid', () => {
  const ds = generateDataset({ ...DEFAULT_DATASET_CONFIG, id: 'spatial_grid', sampleCount: 120, noise: 0.05, seed: 13 });
  const graph = ARCHITECTURE_PRESETS.find((p) => p.id === 'spatial_convnet')!.build([6, 6, 1], 1, 'binary');
  const model = new NeuralNetwork(graph, 13);
  const cfg = { ...DEFAULT_TRAINING_CONFIG, learningRate: 0.03, batchSize: 16 };
  for (let e = 0; e < 20; e++) {
    model.trainEpoch(ds, cfg);
  }
  const ev = evaluateModel(model, ds, 'binary_crossentropy', 'test');
  assert.ok(ev.confusion!.accuracy >= 0.85, `Expected ConvNet accuracy >= 0.85, got ${ev.confusion!.accuracy}`);
});

test('All four optimizers decrease loss on XOR dataset', () => {
  const ds = generateDataset({
    ...DEFAULT_DATASET_CONFIG,
    id: 'xor',
    sampleCount: 160,
    noise: 0.04,
    features: ['x1', 'x2', 'x1_x2'],
    seed: 11,
  });
  const optimizers: OptimizerType[] = ['sgd', 'momentum', 'rmsprop', 'adam'];
  for (const opt of optimizers) {
    const graph = ARCHITECTURE_PRESETS[0].build([3], 1, 'binary');
    const model = new NeuralNetwork(graph, 11);
    const cfg = {
      ...DEFAULT_TRAINING_CONFIG,
      optimizer: opt,
      learningRate: opt === 'sgd' ? 0.15 : 0.04,
      batchSize: 16,
    };
    const initialLoss = model.evaluateSplit(ds.train, 'binary_crossentropy').loss;
    for (let e = 0; e < 25; e++) {
      model.trainEpoch(ds, cfg);
    }
    const finalLoss = model.evaluateSplit(ds.train, 'binary_crossentropy').loss;
    assert.ok(
      finalLoss < initialLoss * 0.6,
      `Optimizer ${opt} failed to reduce loss: ${initialLoss.toFixed(3)} -> ${finalLoss.toFixed(3)}`
    );
  }
});

test('Multiclass Gaussian dataset trains with Softmax + Categorical Cross-Entropy', () => {
  const ds = generateDataset({
    ...DEFAULT_DATASET_CONFIG,
    id: 'gaussian',
    numClasses: 3,
    sampleCount: 180,
    noise: 0.08,
    seed: 21,
  });
  assert.equal(ds.stats.task, 'multiclass');
  assert.equal(ds.stats.outputDim, 3);
  const graph = ARCHITECTURE_PRESETS[0].build([2], 3, 'multiclass');
  const model = new NeuralNetwork(graph, 21);
  const cfg = {
    ...DEFAULT_TRAINING_CONFIG,
    loss: 'categorical_crossentropy' as const,
    learningRate: 0.04,
  };
  for (let e = 0; e < 35; e++) {
    model.trainEpoch(ds, cfg);
  }
  const ev = evaluateModel(model, ds, 'categorical_crossentropy', 'test');
  assert.ok(ev.confusion !== undefined);
  assert.ok(ev.confusion!.accuracy > 0.85, `Expected accuracy > 0.85, got ${ev.confusion!.accuracy}`);
});

test('Hot-swap analyzer classifies safe, partial, and reinit edits accurately', () => {
  const base = ARCHITECTURE_PRESETS[0].build([2], 1, 'binary');
  const actSwap = JSON.parse(JSON.stringify(base));
  actSwap.nodes[1].params.activation = 'relu';
  const safeRes = analyzeArchitectureChange(base, actSwap);
  assert.equal(safeRes.severity, 'safe_hot_swap');
  assert.equal(safeRes.canPreserveWeights, true);

  const widthSwap = JSON.parse(JSON.stringify(base));
  widthSwap.nodes[1].params.units = 8;
  const partialRes = analyzeArchitectureChange(base, widthSwap);
  assert.equal(partialRes.severity, 'partial_preserve');
  assert.ok(partialRes.preservedLayerIds.includes('layer_out'));

  const model = new NeuralNetwork(base, 42);
  const origOutWeight = model.layerStates[3].arrays.weights[0];
  const { preservedCount } = model.applyHotSwap(widthSwap, true, 42);
  assert.ok(preservedCount >= 1);
  assert.equal(model.layerStates[3].arrays.weights[0], origOutWeight);
});

test('Dataset generation, LR schedules, serialization, CSV parser, and Keras export', () => {
  const ds1 = generateDataset({ ...DEFAULT_DATASET_CONFIG, seed: 99, normalization: 'zscore' });
  const ds2 = generateDataset({ ...DEFAULT_DATASET_CONFIG, seed: 99, normalization: 'zscore' });
  assert.equal(ds1.train[0].features[0], ds2.train[0].features[0]);

  const cosineMid = computeScheduledLearningRate(50, {
    learningRate: 0.1,
    lrSchedule: 'cosine',
    lrDecayRate: 0.9,
    lrDecaySteps: 20,
    epochs: 100,
  });
  assert.ok(cosineMid < 0.06 && cosineMid > 0.04);

  const graph = ARCHITECTURE_PRESETS[0].build([2], 1, 'binary');
  const m1 = new NeuralNetwork(graph, 5);
  const serialized = m1.serialize();
  const m2 = new NeuralNetwork(graph, 99);
  m2.deserialize(serialized);
  assert.equal(m1.layerStates[1].arrays.weights[0], m2.layerStates[1].arrays.weights[0]);

  const csvSample = ['x1,x2,y', ...Array.from({ length: 12 }, (_, i) => `${i * 0.1},${i * 0.2},${i % 2}`)].join('\n');
  const parsed = parseCsvDataset(csvSample);
  assert.equal(parsed.error, undefined);
  assert.equal(parsed.task, 'binary');

  const keras = generateKerasCode(graph, DEFAULT_DATASET_CONFIG, DEFAULT_TRAINING_CONFIG);
  assert.ok(keras.includes('keras.Sequential'));
  assert.ok(keras.includes('layers.Dense(6'));
  assert.ok(keras.includes('binary_crossentropy'));
});

test('estimateTrainingSchedule scales with difficulty, params, pacing, and time mode', () => {
  const easyEst = estimateTrainingSchedule(
    { ...DEFAULT_DATASET_CONFIG, id: 'linear', sampleCount: 120, noise: 0.05 },
    { totalParams: 30, totalFlops: 60, isSpatial: false },
    { ...DEFAULT_TRAINING_CONFIG, runMode: 'epochs', epochs: 100, epochPaceMs: 0 }
  );

  const hardEst = estimateTrainingSchedule(
    { ...DEFAULT_DATASET_CONFIG, id: 'spiral', sampleCount: 400, noise: 0.25 },
    { totalParams: 520, totalFlops: 1200, isSpatial: false },
    { ...DEFAULT_TRAINING_CONFIG, runMode: 'epochs', epochs: 100, epochPaceMs: 0 }
  );

  const pacedEst = estimateTrainingSchedule(
    { ...DEFAULT_DATASET_CONFIG, id: 'spiral', sampleCount: 400, noise: 0.25 },
    { totalParams: 520, totalFlops: 1200, isSpatial: false },
    { ...DEFAULT_TRAINING_CONFIG, runMode: 'epochs', epochs: 100, epochPaceMs: 30 }
  );

  const timedEst = estimateTrainingSchedule(
    { ...DEFAULT_DATASET_CONFIG, id: 'xor', sampleCount: 240, noise: 0.1 },
    { totalParams: 120, totalFlops: 300, isSpatial: false },
    { ...DEFAULT_TRAINING_CONFIG, runMode: 'time', timeLimitSeconds: 15, epochPaceMs: 0 }
  );

  const spatialEst = estimateTrainingSchedule(
    { ...DEFAULT_DATASET_CONFIG, id: 'spatial_grid', sampleCount: 240, noise: 0.1 },
    { totalParams: 320, totalFlops: 4000, isSpatial: true },
    { ...DEFAULT_TRAINING_CONFIG, runMode: 'continuous', epochPaceMs: 0 }
  );

  assert.ok(hardEst.recommendedEpochs > easyEst.recommendedEpochs);
  assert.ok(hardEst.estimatedTotalMs > easyEst.estimatedTotalMs);
  assert.ok(pacedEst.estimatedMsPerEpoch >= hardEst.estimatedMsPerEpoch + 29);
  assert.equal(timedEst.estimatedTotalMs, 15000);
  assert.equal(spatialEst.complexityTier, 'Intensive');
  assert.equal(formatDurationEstimate(650), '650ms');
  assert.equal(formatDurationEstimate(12340), '12.3s');
  assert.equal(formatDurationEstimate(95000), '1m 35s');
});

test('PROJECT_TEMPLATES reference valid presets, datasets, and build valid graphs', () => {
  assert.ok(PROJECT_TEMPLATES.length >= 5);
  for (const tpl of PROJECT_TEMPLATES) {
    assert.ok(tpl.datasetId in DATASET_PRESET_META, `Invalid datasetId: ${tpl.datasetId}`);
    const preset = ARCHITECTURE_PRESETS.find((p) => p.id === tpl.presetId);
    assert.ok(preset, `Invalid presetId: ${tpl.presetId}`);
    const dsMeta = DATASET_PRESET_META[tpl.datasetId];
    const inputShape = tpl.datasetId === 'spatial_grid'
      ? [6, 6, 1]
      : [tpl.features ? tpl.features.length : 2];
    const outputUnits = dsMeta.task === 'multiclass' ? 3 : 1;
    const rawGraph = preset.build(inputShape, outputUnits, dsMeta.task);
    const { graph, summary } = validateAndInferGraph(rawGraph);
    assert.equal(summary.isValid, true, `Template ${tpl.id} produced invalid graph`);
    assert.ok(graph.nodes.length >= 2);
  }
});

