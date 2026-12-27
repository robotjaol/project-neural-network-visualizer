import type {
  ActivationType,
  InitType,
  LayerNode,
  LayerParams,
  LayerType,
  TensorShape,
} from '../domain/types';
import { ACTIVATIONS } from './activations';
import { SeededRandom } from './prng';
import { initArray, shapeSize } from './tensor';

export interface LayerFieldSchema {
  key: keyof LayerParams;
  label: string;
  type: 'number' | 'select' | 'boolean';
  min?: number;
  max?: number;
  step?: number;
  options?: { value: string; label: string }[];
  description?: string;
}

export interface LayerRuntimeState {
  layerId: string;
  type: LayerType;
  params: LayerParams;
  inputShape: TensorShape;
  outputShape: TensorShape;
  arrays: Record<string, Float64Array>;
  grads: Record<string, Float64Array>;
  shapes: Record<string, number[]>;
  cache: Record<string, Float64Array | Int32Array | number>;
}

export interface LayerPlugin {
  type: LayerType;
  label: string;
  shortLabel: string;
  category: 'io' | 'core' | 'spatial' | 'regularization' | 'activation';
  description: string;
  mathFormula: string;
  accentColor: string;
  defaultParams: LayerParams;
  configSchema: LayerFieldSchema[];
  validateInput: (inputShape: TensorShape, params: LayerParams) => string | null;
  computeOutputShape: (inputShape: TensorShape, params: LayerParams) => TensorShape;
  paramCount: (inputShape: TensorShape, params: LayerParams) => { trainable: number; nonTrainable: number };
  estimateFlops: (inputShape: TensorShape, outputShape: TensorShape, params: LayerParams) => number;
  initState: (node: LayerNode, inputShape: TensorShape, outputShape: TensorShape, rng: SeededRandom) => LayerRuntimeState;
  forwardBatch: (
    state: LayerRuntimeState,
    input: Float64Array,
    batchSize: number,
    isTraining: boolean,
    rng: SeededRandom
  ) => Float64Array;
  backwardBatch: (
    state: LayerRuntimeState,
    gradOut: Float64Array,
    batchSize: number
  ) => Float64Array;
}

const ACTIVATION_OPTIONS: { value: ActivationType; label: string }[] = [
  { value: 'tanh', label: 'Tanh' },
  { value: 'relu', label: 'ReLU' },
  { value: 'leaky_relu', label: 'Leaky ReLU' },
  { value: 'sigmoid', label: 'Sigmoid' },
  { value: 'linear', label: 'Linear' },
  { value: 'softmax', label: 'Softmax' },
];

const INIT_OPTIONS: { value: InitType; label: string }[] = [
  { value: 'xavier', label: 'Xavier (Glorot)' },
  { value: 'he', label: 'He (Kaiming)' },
  { value: 'normal', label: 'Normal (σ=0.25)' },
  { value: 'uniform', label: 'Uniform (-0.5, 0.5)' },
  { value: 'zeros', label: 'Zeros' },
];

function computeConvOutputDim(size: number, kernel: number, stride: number, padding: 'valid' | 'same'): number {
  if (padding === 'same') {
    return Math.ceil(size / stride);
  }
  return Math.floor((size - kernel) / stride) + 1;
}

function getConvPad(size: number, kernel: number, stride: number, padding: 'valid' | 'same'): number {
  if (padding === 'valid') return 0;
  const out = Math.ceil(size / stride);
  const totalPad = Math.max(0, (out - 1) * stride + kernel - size);
  return Math.floor(totalPad / 2);
}

export const LAYER_REGISTRY: Record<LayerType, LayerPlugin> = {
  input: {
    type: 'input',
    label: 'Input Layer',
    shortLabel: 'Input',
    category: 'io',
    description: 'Defines the feature tensor entering the computational graph.',
    mathFormula: 'x ∈ ℝ^{d₁ × ... × dₖ}',
    accentColor: '#475569',
    defaultParams: { inputShape: [2] },
    configSchema: [],
    validateInput: () => null,
    computeOutputShape: (_input, params) => (params.inputShape ? [...params.inputShape] : [2]),
    paramCount: () => ({ trainable: 0, nonTrainable: 0 }),
    estimateFlops: () => 0,
    initState: (node, inputShape, outputShape) => ({
      layerId: node.id,
      type: 'input',
      params: { ...node.params },
      inputShape: [...inputShape],
      outputShape: [...outputShape],
      arrays: {},
      grads: {},
      shapes: {},
      cache: {},
    }),
    forwardBatch: (state, input) => {
      state.cache.lastOutput = input.slice();
      return input.slice();
    },
    backwardBatch: (_state, gradOut) => gradOut.slice(),
  },

  dense: {
    type: 'dense',
    label: 'Dense (Linear)',
    shortLabel: 'Dense',
    category: 'core',
    description: 'Fully connected affine projection followed by an optional nonlinearity.',
    mathFormula: 'y = φ(xW + b)',
    accentColor: '#2563EB',
    defaultParams: {
      units: 6,
      activation: 'tanh',
      useBias: true,
      initializer: 'xavier',
      l1: 0,
      l2: 0,
    },
    configSchema: [
      { key: 'units', label: 'Neurons', type: 'number', min: 1, max: 64, step: 1, description: 'Number of output units.' },
      { key: 'activation', label: 'Activation', type: 'select', options: ACTIVATION_OPTIONS, description: 'Elementwise nonlinearity.' },
      { key: 'initializer', label: 'Initializer', type: 'select', options: INIT_OPTIONS, description: 'Weight initialization strategy.' },
      { key: 'useBias', label: 'Use Bias', type: 'boolean', description: 'Include learnable bias vector.' },
      { key: 'l1', label: 'L1 Decay', type: 'number', min: 0, max: 0.1, step: 0.001 },
      { key: 'l2', label: 'L2 Decay', type: 'number', min: 0, max: 0.1, step: 0.001 },
    ],
    validateInput: (inputShape) => {
      if (inputShape.length !== 1 || inputShape[0] < 1) {
        return 'Dense requires a 1D vector input. Insert a Flatten layer after spatial layers.';
      }
      return null;
    },
    computeOutputShape: (_input, params) => [Math.max(1, Math.round(params.units ?? 4))],
    paramCount: (inputShape, params) => {
      const inDim = shapeSize(inputShape);
      const outDim = Math.max(1, Math.round(params.units ?? 4));
      const useBias = params.useBias !== false;
      return { trainable: inDim * outDim + (useBias ? outDim : 0), nonTrainable: 0 };
    },
    estimateFlops: (inputShape, outputShape) => 2 * shapeSize(inputShape) * shapeSize(outputShape),
    initState: (node, inputShape, outputShape, rng) => {
      const inDim = inputShape[0];
      const outDim = outputShape[0];
      const act = node.params.activation ?? 'tanh';
      const init: InitType =
        node.params.initializer ?? (act === 'relu' || act === 'leaky_relu' ? 'he' : 'xavier');
      const useBias = node.params.useBias !== false;
      const weights = initArray(inDim * outDim, inDim, outDim, init, rng);
      const arrays: Record<string, Float64Array> = { weights };
      const grads: Record<string, Float64Array> = { weights: new Float64Array(inDim * outDim) };
      const shapes: Record<string, number[]> = { weights: [outDim, inDim] };
      if (useBias) {
        arrays.biases = new Float64Array(outDim);
        grads.biases = new Float64Array(outDim);
        shapes.biases = [outDim];
      }
      return {
        layerId: node.id,
        type: node.type,
        params: { ...node.params },
        inputShape: [...inputShape],
        outputShape: [...outputShape],
        arrays,
        grads,
        shapes,
        cache: {},
      };
    },
    forwardBatch: (state, input, batchSize) => {
      const inDim = state.inputShape[0];
      const outDim = state.outputShape[0];
      const W = state.arrays.weights;
      const b = state.arrays.biases;
      const actType = state.params.activation ?? 'tanh';
      const act = ACTIVATIONS[actType];
      const alpha = state.params.alpha ?? 0.01;

      const preAct = new Float64Array(batchSize * outDim);
      const output = new Float64Array(batchSize * outDim);
      const rowPre = new Float64Array(outDim);
      const rowOut = new Float64Array(outDim);

      for (let n = 0; n < batchSize; n++) {
        const inOff = n * inDim;
        const outOff = n * outDim;
        for (let o = 0; o < outDim; o++) {
          let sum = b ? b[o] : 0;
          const wOff = o * inDim;
          for (let i = 0; i < inDim; i++) {
            sum += W[wOff + i] * input[inOff + i];
          }
          rowPre[o] = sum;
          preAct[outOff + o] = sum;
        }
        act.forward(rowPre, rowOut, alpha);
        output.set(rowOut, outOff);
      }

      state.cache.input = input.slice();
      state.cache.preAct = preAct;
      state.cache.lastOutput = output.slice();
      return output;
    },
    backwardBatch: (state, gradOut, batchSize) => {
      const inDim = state.inputShape[0];
      const outDim = state.outputShape[0];
      const W = state.arrays.weights;
      const dW = state.grads.weights;
      const dB = state.grads.biases;
      const input = state.cache.input as Float64Array;
      const preAct = state.cache.preAct as Float64Array;
      const postAct = state.cache.lastOutput as Float64Array;
      const actType = state.params.activation ?? 'tanh';
      const act = ACTIVATIONS[actType];
      const alpha = state.params.alpha ?? 0.01;

      dW.fill(0);
      if (dB) dB.fill(0);
      const gradIn = new Float64Array(batchSize * inDim);
      const rowPre = new Float64Array(outDim);
      const rowPost = new Float64Array(outDim);
      const rowGradOut = new Float64Array(outDim);
      const delta = new Float64Array(outDim);

      for (let n = 0; n < batchSize; n++) {
        const inOff = n * inDim;
        const outOff = n * outDim;
        for (let o = 0; o < outDim; o++) {
          rowPre[o] = preAct[outOff + o];
          rowPost[o] = postAct[outOff + o];
          rowGradOut[o] = gradOut[outOff + o];
        }
        act.backward(rowPre, rowPost, rowGradOut, delta, alpha);

        for (let o = 0; o < outDim; o++) {
          const d = delta[o];
          if (dB) dB[o] += d;
          const wOff = o * inDim;
          for (let i = 0; i < inDim; i++) {
            dW[wOff + i] += d * input[inOff + i];
            gradIn[inOff + i] += d * W[wOff + i];
          }
        }
      }
      return gradIn;
    },
  },

  output: {
    type: 'output',
    label: 'Output Head',
    shortLabel: 'Output',
    category: 'io',
    description: 'Final projection producing class probabilities or continuous predictions.',
    mathFormula: 'ŷ = φ(xW + b)',
    accentColor: '#0F172A',
    defaultParams: {
      units: 1,
      activation: 'sigmoid',
      useBias: true,
      initializer: 'xavier',
    },
    configSchema: [
      { key: 'units', label: 'Outputs', type: 'number', min: 1, max: 8, step: 1, description: 'Matches number of targets/classes.' },
      { key: 'activation', label: 'Activation', type: 'select', options: ACTIVATION_OPTIONS },
      { key: 'initializer', label: 'Initializer', type: 'select', options: INIT_OPTIONS },
      { key: 'useBias', label: 'Use Bias', type: 'boolean' },
    ],
    validateInput: (inputShape) => {
      if (inputShape.length !== 1 || inputShape[0] < 1) {
        return 'Output requires a 1D vector input. Place Flatten before Output.';
      }
      return null;
    },
    computeOutputShape: (_input, params) => [Math.max(1, Math.round(params.units ?? 1))],
    paramCount: (inputShape, params) => {
      const inDim = shapeSize(inputShape);
      const outDim = Math.max(1, Math.round(params.units ?? 1));
      const useBias = params.useBias !== false;
      return { trainable: inDim * outDim + (useBias ? outDim : 0), nonTrainable: 0 };
    },
    estimateFlops: (inputShape, outputShape) => 2 * shapeSize(inputShape) * shapeSize(outputShape),
    initState: (node, inputShape, outputShape, rng) =>
      LAYER_REGISTRY.dense.initState(node, inputShape, outputShape, rng),
    forwardBatch: (state, input, batchSize, isTraining, rng) =>
      LAYER_REGISTRY.dense.forwardBatch(state, input, batchSize, isTraining, rng),
    backwardBatch: (state, gradOut, batchSize) =>
      LAYER_REGISTRY.dense.backwardBatch(state, gradOut, batchSize),
  },

  activation: {
    type: 'activation',
    label: 'Activation',
    shortLabel: 'Activation',
    category: 'activation',
    description: 'Standalone elementwise or vector nonlinearity preserving tensor shape.',
    mathFormula: 'y = φ(x)',
    accentColor: '#7C3AED',
    defaultParams: { activation: 'relu', alpha: 0.01 },
    configSchema: [
      { key: 'activation', label: 'Function', type: 'select', options: ACTIVATION_OPTIONS },
      { key: 'alpha', label: 'Leaky α', type: 'number', min: 0.001, max: 0.5, step: 0.01 },
    ],
    validateInput: (inputShape) => (shapeSize(inputShape) > 0 ? null : 'Input tensor cannot be empty.'),
    computeOutputShape: (inputShape) => [...inputShape],
    paramCount: () => ({ trainable: 0, nonTrainable: 0 }),
    estimateFlops: (inputShape) => shapeSize(inputShape) * 2,
    initState: (node, inputShape, outputShape) => ({
      layerId: node.id,
      type: 'activation',
      params: { ...node.params },
      inputShape: [...inputShape],
      outputShape: [...outputShape],
      arrays: {},
      grads: {},
      shapes: {},
      cache: {},
    }),
    forwardBatch: (state, input, batchSize) => {
      const size = shapeSize(state.inputShape);
      const act = ACTIVATIONS[state.params.activation ?? 'relu'];
      const alpha = state.params.alpha ?? 0.01;
      const out = new Float64Array(batchSize * size);
      const rowIn = new Float64Array(size);
      const rowOut = new Float64Array(size);
      for (let n = 0; n < batchSize; n++) {
        const off = n * size;
        rowIn.set(input.subarray(off, off + size));
        act.forward(rowIn, rowOut, alpha);
        out.set(rowOut, off);
      }
      state.cache.preAct = input.slice();
      state.cache.lastOutput = out.slice();
      return out;
    },
    backwardBatch: (state, gradOut, batchSize) => {
      const size = shapeSize(state.inputShape);
      const act = ACTIVATIONS[state.params.activation ?? 'relu'];
      const alpha = state.params.alpha ?? 0.01;
      const preAct = state.cache.preAct as Float64Array;
      const postAct = state.cache.lastOutput as Float64Array;
      const gradIn = new Float64Array(batchSize * size);
      const rowPre = new Float64Array(size);
      const rowPost = new Float64Array(size);
      const rowG = new Float64Array(size);
      const rowOut = new Float64Array(size);
      for (let n = 0; n < batchSize; n++) {
        const off = n * size;
        rowPre.set(preAct.subarray(off, off + size));
        rowPost.set(postAct.subarray(off, off + size));
        rowG.set(gradOut.subarray(off, off + size));
        act.backward(rowPre, rowPost, rowG, rowOut, alpha);
        gradIn.set(rowOut, off);
      }
      return gradIn;
    },
  },

  dropout: {
    type: 'dropout',
    label: 'Dropout',
    shortLabel: 'Dropout',
    category: 'regularization',
    description: 'Inverted dropout randomly zeroes activations during training to reduce overfitting.',
    mathFormula: 'y = (x ⊙ m) / (1 - p),  m ~ Bernoulli(1 - p)',
    accentColor: '#D97706',
    defaultParams: { rate: 0.2 },
    configSchema: [
      { key: 'rate', label: 'Drop Rate', type: 'number', min: 0, max: 0.8, step: 0.05, description: 'Fraction of units dropped during training.' },
    ],
    validateInput: (inputShape) => (shapeSize(inputShape) > 0 ? null : 'Input tensor cannot be empty.'),
    computeOutputShape: (inputShape) => [...inputShape],
    paramCount: () => ({ trainable: 0, nonTrainable: 0 }),
    estimateFlops: (inputShape) => shapeSize(inputShape),
    initState: (node, inputShape, outputShape) => ({
      layerId: node.id,
      type: 'dropout',
      params: { ...node.params },
      inputShape: [...inputShape],
      outputShape: [...outputShape],
      arrays: {},
      grads: {},
      shapes: {},
      cache: {},
    }),
    forwardBatch: (state, input, _batchSize, isTraining, rng) => {
      const rate = Math.max(0, Math.min(0.9, state.params.rate ?? 0.2));
      if (!isTraining || rate <= 0) {
        state.cache.mask = new Float64Array(input.length).fill(1);
        state.cache.lastOutput = input.slice();
        return input.slice();
      }
      const scale = 1 / (1 - rate);
      const mask = new Float64Array(input.length);
      const out = new Float64Array(input.length);
      for (let i = 0; i < input.length; i++) {
        const keep = rng.next() >= rate ? scale : 0;
        mask[i] = keep;
        out[i] = input[i] * keep;
      }
      state.cache.mask = mask;
      state.cache.lastOutput = out.slice();
      return out;
    },
    backwardBatch: (state, gradOut) => {
      const mask = state.cache.mask as Float64Array;
      const gradIn = new Float64Array(gradOut.length);
      for (let i = 0; i < gradOut.length; i++) {
        gradIn[i] = gradOut[i] * mask[i];
      }
      return gradIn;
    },
  },

  batchnorm: {
    type: 'batchnorm',
    label: 'Batch Normalization',
    shortLabel: 'BatchNorm',
    category: 'regularization',
    description: 'Normalizes activations across each mini-batch with learnable scale (γ) and shift (β).',
    mathFormula: 'y = γ · (x - μ) / √(σ² + ε) + β',
    accentColor: '#059669',
    defaultParams: { momentum: 0.9, epsilon: 1e-5 },
    configSchema: [
      { key: 'momentum', label: 'Momentum', type: 'number', min: 0.5, max: 0.999, step: 0.01 },
      { key: 'epsilon', label: 'Epsilon', type: 'number', min: 1e-7, max: 1e-2, step: 1e-5 },
    ],
    validateInput: (inputShape) => {
      if (inputShape.length !== 1 || inputShape[0] < 1) {
        return 'BatchNorm currently accepts 1D feature vectors.';
      }
      return null;
    },
    computeOutputShape: (inputShape) => [...inputShape],
    paramCount: (inputShape) => {
      const dim = shapeSize(inputShape);
      return { trainable: dim * 2, nonTrainable: dim * 2 }; // gamma, beta + runningMean, runningVar
    },
    estimateFlops: (inputShape) => shapeSize(inputShape) * 6,
    initState: (node, inputShape, outputShape) => {
      const dim = inputShape[0];
      return {
        layerId: node.id,
        type: 'batchnorm',
        params: { ...node.params },
        inputShape: [...inputShape],
        outputShape: [...outputShape],
        arrays: {
          gamma: new Float64Array(dim).fill(1),
          beta: new Float64Array(dim),
          runningMean: new Float64Array(dim),
          runningVar: new Float64Array(dim).fill(1),
        },
        grads: {
          gamma: new Float64Array(dim),
          beta: new Float64Array(dim),
        },
        shapes: {
          gamma: [dim],
          beta: [dim],
          runningMean: [dim],
          runningVar: [dim],
        },
        cache: {},
      };
    },
    forwardBatch: (state, input, batchSize, isTraining) => {
      const dim = state.inputShape[0];
      const eps = state.params.epsilon ?? 1e-5;
      const mom = state.params.momentum ?? 0.9;
      const gamma = state.arrays.gamma;
      const beta = state.arrays.beta;
      const runMean = state.arrays.runningMean;
      const runVar = state.arrays.runningVar;
      const out = new Float64Array(batchSize * dim);

      if (!isTraining || batchSize <= 1) {
        const xHat = new Float64Array(batchSize * dim);
        const invStd = new Float64Array(dim);
        for (let j = 0; j < dim; j++) {
          invStd[j] = 1 / Math.sqrt(runVar[j] + eps);
        }
        for (let n = 0; n < batchSize; n++) {
          const off = n * dim;
          for (let j = 0; j < dim; j++) {
            const xh = (input[off + j] - runMean[j]) * invStd[j];
            xHat[off + j] = xh;
            out[off + j] = gamma[j] * xh + beta[j];
          }
        }
        state.cache.xHat = xHat;
        state.cache.invStd = invStd;
        state.cache.usedBatchStats = 0;
        state.cache.lastOutput = out.slice();
        return out;
      }

      const mean = new Float64Array(dim);
      const variance = new Float64Array(dim);
      const invStd = new Float64Array(dim);
      const xHat = new Float64Array(batchSize * dim);

      for (let j = 0; j < dim; j++) {
        let sum = 0;
        for (let n = 0; n < batchSize; n++) {
          sum += input[n * dim + j];
        }
        mean[j] = sum / batchSize;
      }
      for (let j = 0; j < dim; j++) {
        let sq = 0;
        for (let n = 0; n < batchSize; n++) {
          const d = input[n * dim + j] - mean[j];
          sq += d * d;
        }
        variance[j] = sq / batchSize;
        invStd[j] = 1 / Math.sqrt(variance[j] + eps);
        runMean[j] = mom * runMean[j] + (1 - mom) * mean[j];
        runVar[j] = mom * runVar[j] + (1 - mom) * variance[j];
      }

      for (let n = 0; n < batchSize; n++) {
        const off = n * dim;
        for (let j = 0; j < dim; j++) {
          const xh = (input[off + j] - mean[j]) * invStd[j];
          xHat[off + j] = xh;
          out[off + j] = gamma[j] * xh + beta[j];
        }
      }

      state.cache.xHat = xHat;
      state.cache.invStd = invStd;
      state.cache.usedBatchStats = 1;
      state.cache.lastOutput = out.slice();
      return out;
    },
    backwardBatch: (state, gradOut, batchSize) => {
      const dim = state.inputShape[0];
      const gamma = state.arrays.gamma;
      const dGamma = state.grads.gamma;
      const dBeta = state.grads.beta;
      const xHat = state.cache.xHat as Float64Array;
      const invStd = state.cache.invStd as Float64Array;
      const usedBatch = state.cache.usedBatchStats === 1;
      const gradIn = new Float64Array(batchSize * dim);

      dGamma.fill(0);
      dBeta.fill(0);

      for (let j = 0; j < dim; j++) {
        let sumG = 0;
        let sumGX = 0;
        for (let n = 0; n < batchSize; n++) {
          const idx = n * dim + j;
          sumG += gradOut[idx];
          sumGX += gradOut[idx] * xHat[idx];
        }
        dBeta[j] = sumG;
        dGamma[j] = sumGX;

        if (!usedBatch || batchSize <= 1) {
          for (let n = 0; n < batchSize; n++) {
            const idx = n * dim + j;
            gradIn[idx] = gradOut[idx] * gamma[j] * invStd[j];
          }
        } else {
          const coeff = gamma[j] * invStd[j] / batchSize;
          for (let n = 0; n < batchSize; n++) {
            const idx = n * dim + j;
            gradIn[idx] = coeff * (batchSize * gradOut[idx] - sumG - xHat[idx] * sumGX);
          }
        }
      }
      return gradIn;
    },
  },

  conv2d: {
    type: 'conv2d',
    label: 'Conv2D',
    shortLabel: 'Conv2D',
    category: 'spatial',
    description: '2D spatial convolution extracting local filter features over [H, W, C] tensors.',
    mathFormula: 'Y[h,w,f] = φ(Σ K[i,j,c,f] · X[h+i,w+j,c] + b[f])',
    accentColor: '#0891B2',
    defaultParams: {
      filters: 4,
      kernelSize: 3,
      stride: 1,
      padding: 'same',
      activation: 'relu',
      useBias: true,
      initializer: 'he',
    },
    configSchema: [
      { key: 'filters', label: 'Filters', type: 'number', min: 1, max: 16, step: 1 },
      { key: 'kernelSize', label: 'Kernel Size', type: 'number', min: 2, max: 5, step: 1 },
      { key: 'stride', label: 'Stride', type: 'number', min: 1, max: 3, step: 1 },
      {
        key: 'padding',
        label: 'Padding',
        type: 'select',
        options: [
          { value: 'same', label: 'Same' },
          { value: 'valid', label: 'Valid' },
        ],
      },
      { key: 'activation', label: 'Activation', type: 'select', options: ACTIVATION_OPTIONS },
      { key: 'useBias', label: 'Use Bias', type: 'boolean' },
    ],
    validateInput: (inputShape, params) => {
      if (inputShape.length !== 3) {
        return 'Conv2D requires a 3D spatial input [H, W, C] (e.g. 2D Pattern Grid dataset).';
      }
      const [h, w] = inputShape;
      const k = Math.max(1, Math.round(params.kernelSize ?? 3));
      const s = Math.max(1, Math.round(params.stride ?? 1));
      const pad = params.padding ?? 'same';
      const outH = computeConvOutputDim(h, k, s, pad);
      const outW = computeConvOutputDim(w, k, s, pad);
      if (outH < 1 || outW < 1) {
        return `Kernel ${k}×${k} produces empty spatial output from [${h}×${w}].`;
      }
      return null;
    },
    computeOutputShape: (inputShape, params) => {
      if (inputShape.length !== 3) return [1, 1, params.filters ?? 4];
      const [h, w] = inputShape;
      const k = Math.max(1, Math.round(params.kernelSize ?? 3));
      const s = Math.max(1, Math.round(params.stride ?? 1));
      const f = Math.max(1, Math.round(params.filters ?? 4));
      const pad = params.padding ?? 'same';
      return [
        Math.max(1, computeConvOutputDim(h, k, s, pad)),
        Math.max(1, computeConvOutputDim(w, k, s, pad)),
        f,
      ];
    },
    paramCount: (inputShape, params) => {
      const inC = inputShape.length === 3 ? inputShape[2] : 1;
      const f = Math.max(1, Math.round(params.filters ?? 4));
      const k = Math.max(1, Math.round(params.kernelSize ?? 3));
      const useBias = params.useBias !== false;
      return { trainable: f * inC * k * k + (useBias ? f : 0), nonTrainable: 0 };
    },
    estimateFlops: (inputShape, outputShape, params) => {
      const inC = inputShape.length === 3 ? inputShape[2] : 1;
      const k = Math.max(1, Math.round(params.kernelSize ?? 3));
      return 2 * shapeSize(outputShape) * inC * k * k;
    },
    initState: (node, inputShape, outputShape, rng) => {
      const inC = inputShape[2];
      const outC = outputShape[2];
      const k = Math.max(1, Math.round(node.params.kernelSize ?? 3));
      const fanIn = inC * k * k;
      const fanOut = outC * k * k;
      const init = node.params.initializer ?? 'he';
      const weights = initArray(outC * inC * k * k, fanIn, fanOut, init, rng);
      const useBias = node.params.useBias !== false;
      const arrays: Record<string, Float64Array> = { weights };
      const grads: Record<string, Float64Array> = { weights: new Float64Array(weights.length) };
      const shapes: Record<string, number[]> = { weights: [outC, inC, k, k] };
      if (useBias) {
        arrays.biases = new Float64Array(outC);
        grads.biases = new Float64Array(outC);
        shapes.biases = [outC];
      }
      return {
        layerId: node.id,
        type: 'conv2d',
        params: { ...node.params },
        inputShape: [...inputShape],
        outputShape: [...outputShape],
        arrays,
        grads,
        shapes,
        cache: {},
      };
    },
    forwardBatch: (state, input, batchSize) => {
      const [inH, inW, inC] = state.inputShape;
      const [outH, outW, outC] = state.outputShape;
      const k = Math.max(1, Math.round(state.params.kernelSize ?? 3));
      const stride = Math.max(1, Math.round(state.params.stride ?? 1));
      const padding = state.params.padding ?? 'same';
      const padH = getConvPad(inH, k, stride, padding);
      const padW = getConvPad(inW, k, stride, padding);
      const W = state.arrays.weights;
      const b = state.arrays.biases;
      const act = ACTIVATIONS[state.params.activation ?? 'relu'];
      const alpha = state.params.alpha ?? 0.01;

      const inSize = inH * inW * inC;
      const outSize = outH * outW * outC;
      const preAct = new Float64Array(batchSize * outSize);
      const out = new Float64Array(batchSize * outSize);

      for (let n = 0; n < batchSize; n++) {
        const xOff = n * inSize;
        const yOff = n * outSize;
        for (let oh = 0; oh < outH; oh++) {
          for (let ow = 0; ow < outW; ow++) {
            for (let f = 0; f < outC; f++) {
              let sum = b ? b[f] : 0;
              for (let ic = 0; ic < inC; ic++) {
                const wBase = ((f * inC + ic) * k) * k;
                for (let kh = 0; kh < k; kh++) {
                  const ih = oh * stride + kh - padH;
                  if (ih < 0 || ih >= inH) continue;
                  for (let kw = 0; kw < k; kw++) {
                    const iw = ow * stride + kw - padW;
                    if (iw < 0 || iw >= inW) continue;
                    sum += W[wBase + kh * k + kw] * input[xOff + (ih * inW + iw) * inC + ic];
                  }
                }
              }
              preAct[yOff + (oh * outW + ow) * outC + f] = sum;
            }
          }
        }
        const rowPre = preAct.subarray(yOff, yOff + outSize);
        const rowOut = new Float64Array(outSize);
        act.forward(rowPre, rowOut, alpha);
        out.set(rowOut, yOff);
      }

      state.cache.input = input.slice();
      state.cache.preAct = preAct;
      state.cache.lastOutput = out.slice();
      return out;
    },
    backwardBatch: (state, gradOut, batchSize) => {
      const [inH, inW, inC] = state.inputShape;
      const [outH, outW, outC] = state.outputShape;
      const k = Math.max(1, Math.round(state.params.kernelSize ?? 3));
      const stride = Math.max(1, Math.round(state.params.stride ?? 1));
      const padding = state.params.padding ?? 'same';
      const padH = getConvPad(inH, k, stride, padding);
      const padW = getConvPad(inW, k, stride, padding);
      const W = state.arrays.weights;
      const dW = state.grads.weights;
      const dB = state.grads.biases;
      const input = state.cache.input as Float64Array;
      const preAct = state.cache.preAct as Float64Array;
      const postAct = state.cache.lastOutput as Float64Array;
      const act = ACTIVATIONS[state.params.activation ?? 'relu'];
      const alpha = state.params.alpha ?? 0.01;

      const inSize = inH * inW * inC;
      const outSize = outH * outW * outC;
      dW.fill(0);
      if (dB) dB.fill(0);
      const gradIn = new Float64Array(batchSize * inSize);
      const delta = new Float64Array(outSize);

      for (let n = 0; n < batchSize; n++) {
        const xOff = n * inSize;
        const yOff = n * outSize;
        act.backward(
          preAct.subarray(yOff, yOff + outSize),
          postAct.subarray(yOff, yOff + outSize),
          gradOut.subarray(yOff, yOff + outSize),
          delta,
          alpha
        );

        for (let oh = 0; oh < outH; oh++) {
          for (let ow = 0; ow < outW; ow++) {
            for (let f = 0; f < outC; f++) {
              const d = delta[(oh * outW + ow) * outC + f];
              if (dB) dB[f] += d;
              for (let ic = 0; ic < inC; ic++) {
                const wBase = ((f * inC + ic) * k) * k;
                for (let kh = 0; kh < k; kh++) {
                  const ih = oh * stride + kh - padH;
                  if (ih < 0 || ih >= inH) continue;
                  for (let kw = 0; kw < k; kw++) {
                    const iw = ow * stride + kw - padW;
                    if (iw < 0 || iw >= inW) continue;
                    const xIdx = xOff + (ih * inW + iw) * inC + ic;
                    const wIdx = wBase + kh * k + kw;
                    dW[wIdx] += d * input[xIdx];
                    gradIn[xIdx] += d * W[wIdx];
                  }
                }
              }
            }
          }
        }
      }
      return gradIn;
    },
  },

  maxpool2d: {
    type: 'maxpool2d',
    label: 'MaxPool2D',
    shortLabel: 'MaxPool',
    category: 'spatial',
    description: 'Downsamples spatial feature maps by taking the maximum activation per window.',
    mathFormula: 'Y[h,w,c] = max X[h·s+i, w·s+j, c]',
    accentColor: '#0284C7',
    defaultParams: { poolSize: 2, stride: 2 },
    configSchema: [
      { key: 'poolSize', label: 'Pool Size', type: 'number', min: 2, max: 4, step: 1 },
      { key: 'stride', label: 'Stride', type: 'number', min: 1, max: 4, step: 1 },
    ],
    validateInput: (inputShape, params) => {
      if (inputShape.length !== 3) return 'MaxPool2D requires a 3D spatial input [H, W, C].';
      const p = Math.max(1, Math.round(params.poolSize ?? 2));
      const s = Math.max(1, Math.round(params.stride ?? p));
      if (Math.floor((inputShape[0] - p) / s) + 1 < 1 || Math.floor((inputShape[1] - p) / s) + 1 < 1) {
        return `Pool size ${p} exceeds spatial dimensions [${inputShape[0]}×${inputShape[1]}].`;
      }
      return null;
    },
    computeOutputShape: (inputShape, params) => {
      if (inputShape.length !== 3) return [1, 1, 1];
      const p = Math.max(1, Math.round(params.poolSize ?? 2));
      const s = Math.max(1, Math.round(params.stride ?? p));
      return [
        Math.max(1, Math.floor((inputShape[0] - p) / s) + 1),
        Math.max(1, Math.floor((inputShape[1] - p) / s) + 1),
        inputShape[2],
      ];
    },
    paramCount: () => ({ trainable: 0, nonTrainable: 0 }),
    estimateFlops: (inputShape) => shapeSize(inputShape),
    initState: (node, inputShape, outputShape) => ({
      layerId: node.id,
      type: 'maxpool2d',
      params: { ...node.params },
      inputShape: [...inputShape],
      outputShape: [...outputShape],
      arrays: {},
      grads: {},
      shapes: {},
      cache: {},
    }),
    forwardBatch: (state, input, batchSize) => {
      const [inH, inW, C] = state.inputShape;
      const [outH, outW] = state.outputShape;
      const p = Math.max(1, Math.round(state.params.poolSize ?? 2));
      const s = Math.max(1, Math.round(state.params.stride ?? p));
      const inSize = inH * inW * C;
      const outSize = outH * outW * C;
      const out = new Float64Array(batchSize * outSize);
      const maxIdx = new Int32Array(batchSize * outSize);

      for (let n = 0; n < batchSize; n++) {
        const xOff = n * inSize;
        const yOff = n * outSize;
        for (let oh = 0; oh < outH; oh++) {
          for (let ow = 0; ow < outW; ow++) {
            for (let c = 0; c < C; c++) {
              let best = -Infinity;
              let bestI = 0;
              for (let kh = 0; kh < p; kh++) {
                for (let kw = 0; kw < p; kw++) {
                  const ih = oh * s + kh;
                  const iw = ow * s + kw;
                  const idx = xOff + (ih * inW + iw) * C + c;
                  if (input[idx] > best) {
                    best = input[idx];
                    bestI = idx;
                  }
                }
              }
              const oIdx = yOff + (oh * outW + ow) * C + c;
              out[oIdx] = best;
              maxIdx[oIdx] = bestI;
            }
          }
        }
      }
      state.cache.maxIdx = maxIdx;
      state.cache.lastOutput = out.slice();
      return out;
    },
    backwardBatch: (state, gradOut, batchSize) => {
      const inSize = shapeSize(state.inputShape);
      const maxIdx = state.cache.maxIdx as Int32Array;
      const gradIn = new Float64Array(batchSize * inSize);
      for (let i = 0; i < gradOut.length; i++) {
        gradIn[maxIdx[i]] += gradOut[i];
      }
      return gradIn;
    },
  },

  avgpool2d: {
    type: 'avgpool2d',
    label: 'AvgPool2D',
    shortLabel: 'AvgPool',
    category: 'spatial',
    description: 'Downsamples spatial feature maps by computing the mean activation per window.',
    mathFormula: 'Y[h,w,c] = (1/p²) Σ X[h·s+i, w·s+j, c]',
    accentColor: '#0369A1',
    defaultParams: { poolSize: 2, stride: 2 },
    configSchema: [
      { key: 'poolSize', label: 'Pool Size', type: 'number', min: 2, max: 4, step: 1 },
      { key: 'stride', label: 'Stride', type: 'number', min: 1, max: 4, step: 1 },
    ],
    validateInput: (inputShape, params) => LAYER_REGISTRY.maxpool2d.validateInput(inputShape, params),
    computeOutputShape: (inputShape, params) => LAYER_REGISTRY.maxpool2d.computeOutputShape(inputShape, params),
    paramCount: () => ({ trainable: 0, nonTrainable: 0 }),
    estimateFlops: (inputShape) => shapeSize(inputShape),
    initState: (node, inputShape, outputShape) => ({
      layerId: node.id,
      type: 'avgpool2d',
      params: { ...node.params },
      inputShape: [...inputShape],
      outputShape: [...outputShape],
      arrays: {},
      grads: {},
      shapes: {},
      cache: {},
    }),
    forwardBatch: (state, input, batchSize) => {
      const [inH, inW, C] = state.inputShape;
      const [outH, outW] = state.outputShape;
      const p = Math.max(1, Math.round(state.params.poolSize ?? 2));
      const s = Math.max(1, Math.round(state.params.stride ?? p));
      const invArea = 1 / (p * p);
      const inSize = inH * inW * C;
      const outSize = outH * outW * C;
      const out = new Float64Array(batchSize * outSize);

      for (let n = 0; n < batchSize; n++) {
        const xOff = n * inSize;
        const yOff = n * outSize;
        for (let oh = 0; oh < outH; oh++) {
          for (let ow = 0; ow < outW; ow++) {
            for (let c = 0; c < C; c++) {
              let sum = 0;
              for (let kh = 0; kh < p; kh++) {
                for (let kw = 0; kw < p; kw++) {
                  const ih = oh * s + kh;
                  const iw = ow * s + kw;
                  sum += input[xOff + (ih * inW + iw) * C + c];
                }
              }
              out[yOff + (oh * outW + ow) * C + c] = sum * invArea;
            }
          }
        }
      }
      state.cache.lastOutput = out.slice();
      return out;
    },
    backwardBatch: (state, gradOut, batchSize) => {
      const [inH, inW, C] = state.inputShape;
      const [outH, outW] = state.outputShape;
      const p = Math.max(1, Math.round(state.params.poolSize ?? 2));
      const s = Math.max(1, Math.round(state.params.stride ?? p));
      const invArea = 1 / (p * p);
      const inSize = inH * inW * C;
      const outSize = outH * outW * C;
      const gradIn = new Float64Array(batchSize * inSize);

      for (let n = 0; n < batchSize; n++) {
        const xOff = n * inSize;
        const yOff = n * outSize;
        for (let oh = 0; oh < outH; oh++) {
          for (let ow = 0; ow < outW; ow++) {
            for (let c = 0; c < C; c++) {
              const g = gradOut[yOff + (oh * outW + ow) * C + c] * invArea;
              for (let kh = 0; kh < p; kh++) {
                for (let kw = 0; kw < p; kw++) {
                  const ih = oh * s + kh;
                  const iw = ow * s + kw;
                  gradIn[xOff + (ih * inW + iw) * C + c] += g;
                }
              }
            }
          }
        }
      }
      return gradIn;
    },
  },

  flatten: {
    type: 'flatten',
    label: 'Flatten',
    shortLabel: 'Flatten',
    category: 'spatial',
    description: 'Reshapes multi-dimensional tensors [H, W, C] into a 1D vector [H·W·C].',
    mathFormula: 'ℝ^{H×W×C} → ℝ^{H·W·C}',
    accentColor: '#64748B',
    defaultParams: {},
    configSchema: [],
    validateInput: (inputShape) => (shapeSize(inputShape) > 0 ? null : 'Input tensor cannot be empty.'),
    computeOutputShape: (inputShape) => [Math.max(1, shapeSize(inputShape))],
    paramCount: () => ({ trainable: 0, nonTrainable: 0 }),
    estimateFlops: () => 0,
    initState: (node, inputShape, outputShape) => ({
      layerId: node.id,
      type: 'flatten',
      params: { ...node.params },
      inputShape: [...inputShape],
      outputShape: [...outputShape],
      arrays: {},
      grads: {},
      shapes: {},
      cache: {},
    }),
    forwardBatch: (state, input) => {
      state.cache.lastOutput = input.slice();
      return input.slice();
    },
    backwardBatch: (_state, gradOut) => gradOut.slice(),
  },
};

export const LAYER_LIST: LayerPlugin[] = Object.values(LAYER_REGISTRY);
export const ADDABLE_LAYER_TYPES: LayerType[] = [
  'dense',
  'activation',
  'dropout',
  'batchnorm',
  'conv2d',
  'maxpool2d',
  'avgpool2d',
  'flatten',
];
