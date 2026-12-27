import type {
  ComputationalGraph,
  DatasetSplit,
  EpochMetrics,
  LayerInspectionData,
  ModelSummary,
  SamplePoint,
  SerializedLayerState,
  SerializedModelState,
  TrainingConfig,
} from '../domain/types';
import { SCHEMA_VERSION } from '../domain/config';
import { validateAndInferGraph } from './graph';
import { LAYER_REGISTRY, type LayerRuntimeState } from './layers';
import { LOSSES } from './losses';
import { computeScheduledLearningRate, ParameterOptimizer } from './optimizers';
import { SeededRandom } from './prng';
import { arrayStats, isFiniteArray, shapeSize } from './tensor';

export interface NumericalGuardError {
  code: 'NAN_GRADIENT' | 'NAN_LOSS' | 'INVALID_GRAPH' | 'SHAPE_MISMATCH';
  message: string;
}

export class NeuralNetwork {
  public graph: ComputationalGraph;
  public summary: ModelSummary;
  public layerStates: LayerRuntimeState[] = [];
  public optimizer = new ParameterOptimizer();
  public epoch = 0;
  public rng: SeededRandom;
  private initSeed: number;

  constructor(graph: ComputationalGraph, seed = 42) {
    this.initSeed = seed;
    this.rng = new SeededRandom(seed);
    const validated = validateAndInferGraph(graph);
    this.graph = validated.graph;
    this.summary = validated.summary;
    this.initializeWeights(seed);
  }

  initializeWeights(seed = this.initSeed): void {
    this.initSeed = seed;
    this.rng = new SeededRandom(seed);
    this.optimizer.reset();
    this.epoch = 0;
    this.layerStates = [];

    if (!this.summary.isValid) {
      throw new Error(
        this.summary.issues.find((i) => i.severity === 'error')?.message ?? 'Invalid model graph.'
      );
    }

    const nodeMap = new Map(this.graph.nodes.map((n) => [n.id, n]));
    for (const nodeId of this.summary.orderedNodeIds) {
      const node = nodeMap.get(nodeId);
      if (!node) continue;
      const plugin = LAYER_REGISTRY[node.type];
      const state = plugin.initState(
        node,
        node.inputShape ?? [1],
        node.outputShape ?? [1],
        this.rng
      );
      this.layerStates.push(state);
    }
  }

  /**
   * Hot-swaps the network topology/hyperparameters, preserving compatible layer weights when requested.
   */
  applyHotSwap(
    nextGraph: ComputationalGraph,
    preserveWeights: boolean,
    seed = this.initSeed
  ): { preservedCount: number; reinitCount: number } {
    const validated = validateAndInferGraph(nextGraph);
    if (!validated.summary.isValid) {
      throw new Error(
        validated.summary.issues.find((i) => i.severity === 'error')?.message ?? 'Invalid model graph.'
      );
    }

    const prevStatesById = new Map(this.layerStates.map((s) => [s.layerId, s]));
    const nextStates: LayerRuntimeState[] = [];
    const nodeMap = new Map(validated.graph.nodes.map((n) => [n.id, n]));
    const rng = new SeededRandom(seed + this.epoch * 9973);

    let preservedCount = 0;
    let reinitCount = 0;

    for (const nodeId of validated.summary.orderedNodeIds) {
      const node = nodeMap.get(nodeId);
      if (!node) continue;
      const plugin = LAYER_REGISTRY[node.type];
      const fresh = plugin.initState(
        node,
        node.inputShape ?? [1],
        node.outputShape ?? [1],
        rng
      );

      const prev = prevStatesById.get(nodeId);
      if (preserveWeights && prev && prev.type === fresh.type) {
        const keysMatch =
          Object.keys(fresh.arrays).length === Object.keys(prev.arrays).length &&
          Object.keys(fresh.arrays).every(
            (k) => prev.arrays[k] && prev.arrays[k].length === fresh.arrays[k].length
          );
        if (keysMatch) {
          for (const k of Object.keys(fresh.arrays)) {
            fresh.arrays[k].set(prev.arrays[k]);
          }
          preservedCount++;
        } else {
          reinitCount++;
        }
      } else {
        reinitCount++;
      }
      nextStates.push(fresh);
    }

    this.graph = validated.graph;
    this.summary = validated.summary;
    this.layerStates = nextStates;
    // Reset optimizer buffers when layer structure or array sizes changed
    if (reinitCount > 0) {
      this.optimizer.reset();
    }
    return { preservedCount, reinitCount };
  }

  forwardBatch(input: Float64Array, batchSize: number, isTraining: boolean): Float64Array {
    let curr = input;
    for (let i = 0; i < this.layerStates.length; i++) {
      const state = this.layerStates[i];
      const plugin = LAYER_REGISTRY[state.type];
      curr = plugin.forwardBatch(state, curr, batchSize, isTraining, this.rng);
    }
    return curr;
  }

  predict(sample: Float64Array): Float64Array {
    return this.forwardBatch(sample, 1, false);
  }

  predictBatch(inputs: Float64Array, batchSize: number): Float64Array {
    return this.forwardBatch(inputs, batchSize, false);
  }

  backwardBatch(lossGrad: Float64Array, batchSize: number): void {
    let grad = lossGrad;
    for (let i = this.layerStates.length - 1; i >= 0; i--) {
      const state = this.layerStates[i];
      const plugin = LAYER_REGISTRY[state.type];
      grad = plugin.backwardBatch(state, grad, batchSize);
    }
  }

  computeLossAndGrad(
    batchX: Float64Array,
    batchY: Float64Array,
    batchSize: number,
    lossType: TrainingConfig['loss'],
    isTraining: boolean
  ): { loss: number; output: Float64Array; gradOut: Float64Array } {
    const outDim = shapeSize(this.summary.outputShape);
    const output = this.forwardBatch(batchX, batchSize, isTraining);
    const lossSpec = LOSSES[lossType];
    const gradOut = new Float64Array(batchSize * outDim);
    const rowPred = new Float64Array(outDim);
    const rowTarget = new Float64Array(outDim);
    const rowGrad = new Float64Array(outDim);

    let totalLoss = 0;
    for (let n = 0; n < batchSize; n++) {
      const off = n * outDim;
      rowPred.set(output.subarray(off, off + outDim));
      rowTarget.set(batchY.subarray(off, off + outDim));
      totalLoss += lossSpec.compute(rowPred, rowTarget);
      lossSpec.gradient(rowPred, rowTarget, rowGrad);
      for (let j = 0; j < outDim; j++) {
        gradOut[off + j] = rowGrad[j] / batchSize;
      }
    }

    return { loss: totalLoss / batchSize, output, gradOut };
  }

  /**
   * Trains one full epoch across `dataset.train` using shuffled mini-batches.
   */
  trainEpoch(dataset: DatasetSplit, config: TrainingConfig): {
    metrics: EpochMetrics;
    error?: NumericalGuardError;
  } {
    const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
    const trainSamples = dataset.train;
    if (trainSamples.length === 0) {
      return {
        metrics: {
          epoch: this.epoch,
          trainLoss: 0,
          valLoss: 0,
          trainAcc: 0,
          valAcc: 0,
          learningRate: config.learningRate,
          gradNorm: 0,
          elapsedMs: 0,
          batchCount: 0,
        },
      };
    }

    const indices = config.shuffleEachEpoch
      ? this.rng.shuffle(trainSamples.map((_, i) => i))
      : trainSamples.map((_, i) => i);

    const inDim = shapeSize(this.summary.inputShape);
    const outDim = shapeSize(this.summary.outputShape);
    const batchSize = Math.max(1, Math.min(config.batchSize, trainSamples.length));
    const lr = computeScheduledLearningRate(this.epoch, config);

    let batchCount = 0;
    let totalGradNormSq = 0;

    for (let start = 0; start < indices.length; start += batchSize) {
      const end = Math.min(indices.length, start + batchSize);
      const curBatch = end - start;
      const batchX = new Float64Array(curBatch * inDim);
      const batchY = new Float64Array(curBatch * outDim);

      for (let n = 0; n < curBatch; n++) {
        const pt = trainSamples[indices[start + n]];
        batchX.set(pt.features.subarray(0, inDim), n * inDim);
        batchY.set(pt.target.subarray(0, outDim), n * outDim);
      }

      const { loss, gradOut } = this.computeLossAndGrad(batchX, batchY, curBatch, config.loss, true);
      if (!Number.isFinite(loss)) {
        return {
          metrics: this.evaluateQuick(dataset, config, lr, 0, batchCount, t0),
          error: {
            code: 'NAN_LOSS',
            message: 'Numerical instability detected (NaN/Infinite loss). Try lowering the learning rate or adding BatchNorm.',
          },
        };
      }

      this.backwardBatch(gradOut, curBatch);

      // Compute global gradient L2 norm & verify numerical integrity
      let normSq = 0;
      for (const state of this.layerStates) {
        for (const gArr of Object.values(state.grads)) {
          if (!isFiniteArray(gArr)) {
            return {
              metrics: this.evaluateQuick(dataset, config, lr, 0, batchCount, t0),
              error: {
                code: 'NAN_GRADIENT',
                message: `NaN or Infinite gradient detected in layer "${state.layerId}". Lower learning rate or enable tighter gradient clipping.`,
              },
            };
          }
          for (let i = 0; i < gArr.length; i++) {
            normSq += gArr[i] * gArr[i];
          }
        }
      }

      const gradNorm = Math.sqrt(normSq);
      totalGradNormSq += gradNorm;

      // Optional global norm gradient clipping
      const clipScale =
        config.gradientClipNorm > 0 && gradNorm > config.gradientClipNorm
          ? config.gradientClipNorm / (gradNorm + 1e-12)
          : 1;

      this.optimizer.beginStep();
      for (const state of this.layerStates) {
        for (const [paramKey, paramArr] of Object.entries(state.arrays)) {
          const gradArr = state.grads[paramKey];
          if (!gradArr) continue;
          if (clipScale !== 1) {
            for (let i = 0; i < gradArr.length; i++) gradArr[i] *= clipScale;
          }
          const isWeight = paramKey === 'weights';
          this.optimizer.update(
            `${state.layerId}:${paramKey}`,
            paramArr,
            gradArr,
            lr,
            {
              optimizer: config.optimizer,
              beta1: config.beta1,
              beta2: config.beta2,
              momentum: config.momentum,
              rmsDecay: config.rmsDecay,
              regularization: config.regularization,
              regularizationRate: config.regularizationRate,
              applyRegularization: isWeight,
              layerL1: isWeight ? state.params.l1 : 0,
              layerL2: isWeight ? state.params.l2 : 0,
            }
          );
        }
      }

      batchCount++;
    }

    this.epoch += 1;
    const avgGradNorm = batchCount > 0 ? totalGradNormSq / batchCount : 0;
    const metrics = this.evaluateQuick(dataset, config, lr, avgGradNorm, batchCount, t0);
    return { metrics };
  }

  evaluateSplit(samples: SamplePoint[], lossType: TrainingConfig['loss']): { loss: number; acc: number } {
    if (samples.length === 0) return { loss: 0, acc: 0 };
    const inDim = shapeSize(this.summary.inputShape);
    const outDim = shapeSize(this.summary.outputShape);
    const batchX = new Float64Array(samples.length * inDim);
    const batchY = new Float64Array(samples.length * outDim);
    for (let n = 0; n < samples.length; n++) {
      batchX.set(samples[n].features.subarray(0, inDim), n * inDim);
      batchY.set(samples[n].target.subarray(0, outDim), n * outDim);
    }
    const { loss, output } = this.computeLossAndGrad(batchX, batchY, samples.length, lossType, false);

    if (this.graph.task === 'regression') {
      let meanY = 0;
      for (let n = 0; n < samples.length; n++) meanY += samples[n].target[0];
      meanY /= samples.length;
      let ssRes = 0;
      let ssTot = 0;
      for (let n = 0; n < samples.length; n++) {
        const y = samples[n].target[0];
        const yh = output[n * outDim];
        ssRes += (y - yh) * (y - yh);
        ssTot += (y - meanY) * (y - meanY);
      }
      const r2 = ssTot > 1e-12 ? Math.max(-1, Math.min(1, 1 - ssRes / ssTot)) : 0;
      return { loss, acc: Math.max(0, r2) };
    }

    let correct = 0;
    for (let n = 0; n < samples.length; n++) {
      const off = n * outDim;
      if (this.graph.task === 'binary') {
        const predClass = output[off] >= 0.5 ? 1 : 0;
        const trueClass = samples[n].label >= 0.5 ? 1 : 0;
        if (predClass === trueClass) correct++;
      } else {
        let bestIdx = 0;
        let bestVal = output[off];
        for (let c = 1; c < outDim; c++) {
          if (output[off + c] > bestVal) {
            bestVal = output[off + c];
            bestIdx = c;
          }
        }
        if (bestIdx === samples[n].label) correct++;
      }
    }
    return { loss, acc: correct / samples.length };
  }

  private evaluateQuick(
    dataset: DatasetSplit,
    config: TrainingConfig,
    lr: number,
    gradNorm: number,
    batchCount: number,
    t0: number
  ): EpochMetrics {
    const trainEval = this.evaluateSplit(dataset.train, config.loss);
    const valSet = dataset.val.length > 0 ? dataset.val : dataset.test;
    const valEval = this.evaluateSplit(valSet, config.loss);
    const elapsed = (typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0;
    return {
      epoch: this.epoch,
      trainLoss: trainEval.loss,
      valLoss: valEval.loss,
      trainAcc: trainEval.acc,
      valAcc: valEval.acc,
      learningRate: lr,
      gradNorm,
      elapsedMs: elapsed,
      batchCount,
    };
  }

  /**
   * Computes a structured inspection snapshot of every layer's weights, biases,
   * gradients, and live activations for visualization and interactive probing.
   */
  inspectLayers(probeSample?: Float64Array): LayerInspectionData[] {
    if (probeSample && probeSample.length === shapeSize(this.summary.inputShape)) {
      this.forwardBatch(probeSample, 1, false);
    }

    const nodeMap = new Map(this.graph.nodes.map((n) => [n.id, n]));
    return this.layerStates.map((state) => {
      const node = nodeMap.get(state.layerId);
      const data: LayerInspectionData = {
        id: state.layerId,
        name: node?.name ?? state.type,
        type: state.type,
        inputShape: [...state.inputShape],
        outputShape: [...state.outputShape],
      };

      const lastOut = state.cache.lastOutput as Float64Array | undefined;
      if (lastOut) {
        const outSize = shapeSize(state.outputShape);
        data.lastActivations = Array.from(lastOut.subarray(0, outSize));
        let deadCount = 0;
        for (let i = 0; i < outSize; i++) {
          if (Math.abs(lastOut[i]) < 1e-6) deadCount++;
        }
        data.deadNeuronRatio = outSize > 0 ? deadCount / outSize : 0;
      }

      if (state.type === 'dense' || state.type === 'output') {
        const outDim = state.outputShape[0];
        const inDim = state.inputShape[0];
        const W = state.arrays.weights;
        const dW = state.grads.weights;
        const B = state.arrays.biases;
        const dB = state.grads.biases;
        if (W) {
          const rows: number[][] = [];
          const gRows: number[][] = [];
          for (let o = 0; o < outDim; o++) {
            rows.push(Array.from(W.subarray(o * inDim, (o + 1) * inDim)));
            if (dW) gRows.push(Array.from(dW.subarray(o * inDim, (o + 1) * inDim)));
          }
          data.weights = rows;
          data.gradients = gRows;
          data.weightShape = [outDim, inDim];
          const wStats = arrayStats(W);
          data.weightMean = wStats.mean;
          data.weightStd = wStats.std;
        }
        if (dW) {
          const gStats = arrayStats(dW);
          data.gradMeanAbs = gStats.meanAbs;
          data.gradMaxAbs = gStats.maxAbs;
        }
        if (B) data.biases = Array.from(B);
        if (dB) data.biasGradients = Array.from(dB);
      } else if (state.type === 'conv2d') {
        const W = state.arrays.weights;
        const dW = state.grads.weights;
        const [outC, inC, kH, kW] = state.shapes.weights;
        if (W) {
          const filters: number[][][][] = [];
          const flatRows: number[][] = [];
          for (let f = 0; f < outC; f++) {
            const chanArr: number[][][] = [];
            const row: number[] = [];
            for (let ic = 0; ic < inC; ic++) {
              const grid: number[][] = [];
              for (let kh = 0; kh < kH; kh++) {
                const gr: number[] = [];
                for (let kw = 0; kw < kW; kw++) {
                  const val = W[((f * inC + ic) * kH + kh) * kW + kw];
                  gr.push(val);
                  row.push(val);
                }
                grid.push(gr);
              }
              chanArr.push(grid);
            }
            filters.push(chanArr);
            flatRows.push(row);
          }
          data.spatialFilters = filters;
          data.weights = flatRows;
          data.weightShape = [outC, inC, kH, kW];
          const ws = arrayStats(W);
          data.weightMean = ws.mean;
          data.weightStd = ws.std;
        }
        if (dW) {
          const gs = arrayStats(dW);
          data.gradMeanAbs = gs.meanAbs;
          data.gradMaxAbs = gs.maxAbs;
        }
        if (state.arrays.biases) data.biases = Array.from(state.arrays.biases);
      } else if (state.type === 'batchnorm') {
        const gamma = state.arrays.gamma;
        const beta = state.arrays.beta;
        const dG = state.grads.gamma;
        if (gamma) {
          data.weights = [Array.from(gamma)];
          data.weightShape = [gamma.length];
          const ws = arrayStats(gamma);
          data.weightMean = ws.mean;
          data.weightStd = ws.std;
        }
        if (beta) data.biases = Array.from(beta);
        if (dG) {
          const gs = arrayStats(dG);
          data.gradMeanAbs = gs.meanAbs;
          data.gradMaxAbs = gs.maxAbs;
        }
      }

      if (state.outputShape.length === 3 && lastOut) {
        const [h, w, c] = state.outputShape;
        const spatial: number[][][] = [];
        for (let r = 0; r < h; r++) {
          const row: number[][] = [];
          for (let col = 0; col < w; col++) {
            const channels: number[] = [];
            for (let ch = 0; ch < c; ch++) {
              channels.push(lastOut[(r * w + col) * c + ch]);
            }
            row.push(channels);
          }
          spatial.push(row);
        }
        data.spatialActivations = spatial;
      }

      return data;
    });
  }

  serialize(): SerializedModelState {
    const layers: SerializedLayerState[] = this.layerStates.map((s) => {
      const arrays: Record<string, number[]> = {};
      for (const [k, arr] of Object.entries(s.arrays)) {
        arrays[k] = Array.from(arr);
      }
      return {
        layerId: s.layerId,
        type: s.type,
        arrays,
        shapes: { ...s.shapes },
      };
    });
    return {
      schemaVersion: SCHEMA_VERSION,
      graphId: this.graph.id,
      step: this.optimizer.stepCount,
      epoch: this.epoch,
      layers,
      optimizerState: this.optimizer.serialize(),
    };
  }

  deserialize(state: SerializedModelState): void {
    const byId = new Map(state.layers.map((l) => [l.layerId, l]));
    for (const runtime of this.layerStates) {
      const saved = byId.get(runtime.layerId);
      if (!saved || saved.type !== runtime.type) continue;
      for (const [k, vals] of Object.entries(saved.arrays)) {
        if (runtime.arrays[k] && runtime.arrays[k].length === vals.length) {
          runtime.arrays[k].set(vals);
        }
      }
    }
    this.epoch = state.epoch;
    this.optimizer.deserialize(state.optimizerState);
  }
}
