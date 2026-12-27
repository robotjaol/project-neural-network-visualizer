import type { ActivationType } from '../domain/types';

export interface ActivationSpec {
  id: ActivationType;
  label: string;
  formula: string;
  derivativeFormula: string;
  range: string;
  description: string;
  forward: (input: Float64Array, out: Float64Array, alpha?: number) => void;
  backward: (
    preAct: Float64Array,
    postAct: Float64Array,
    gradOut: Float64Array,
    gradIn: Float64Array,
    alpha?: number
  ) => void;
}

export function sigmoidScalar(x: number): number {
  if (x >= 0) {
    const z = Math.exp(-x);
    return 1 / (1 + z);
  }
  const z = Math.exp(x);
  return z / (1 + z);
}

export const ACTIVATIONS: Record<ActivationType, ActivationSpec> = {
  relu: {
    id: 'relu',
    label: 'ReLU',
    formula: 'f(x) = max(0, x)',
    derivativeFormula: "f'(x) = 1 if x > 0 else 0",
    range: '[0, ∞)',
    description: 'Rectified Linear Unit; sparse activations that avoid vanishing gradients in positive regime.',
    forward(input, out) {
      for (let i = 0; i < input.length; i++) {
        out[i] = input[i] > 0 ? input[i] : 0;
      }
    },
    backward(preAct, _postAct, gradOut, gradIn) {
      for (let i = 0; i < preAct.length; i++) {
        gradIn[i] = preAct[i] > 0 ? gradOut[i] : 0;
      }
    },
  },
  leaky_relu: {
    id: 'leaky_relu',
    label: 'Leaky ReLU',
    formula: 'f(x) = x if x > 0 else αx',
    derivativeFormula: "f'(x) = 1 if x > 0 else α",
    range: '(-∞, ∞)',
    description: 'Retains a small negative slope (α = 0.01) to prevent permanently dead neurons.',
    forward(input, out, alpha = 0.01) {
      for (let i = 0; i < input.length; i++) {
        out[i] = input[i] > 0 ? input[i] : alpha * input[i];
      }
    },
    backward(preAct, _postAct, gradOut, gradIn, alpha = 0.01) {
      for (let i = 0; i < preAct.length; i++) {
        gradIn[i] = preAct[i] > 0 ? gradOut[i] : alpha * gradOut[i];
      }
    },
  },
  sigmoid: {
    id: 'sigmoid',
    label: 'Sigmoid',
    formula: 'σ(x) = 1 / (1 + e⁻ˣ)',
    derivativeFormula: "σ'(x) = σ(x)(1 - σ(x))",
    range: '(0, 1)',
    description: 'Squashes logits into probabilities; ideal for binary classification outputs.',
    forward(input, out) {
      for (let i = 0; i < input.length; i++) {
        out[i] = sigmoidScalar(input[i]);
      }
    },
    backward(_preAct, postAct, gradOut, gradIn) {
      for (let i = 0; i < postAct.length; i++) {
        const s = postAct[i];
        gradIn[i] = gradOut[i] * s * (1 - s);
      }
    },
  },
  tanh: {
    id: 'tanh',
    label: 'Tanh',
    formula: 'tanh(x) = (eˣ - e⁻ˣ) / (eˣ + e⁻ˣ)',
    derivativeFormula: "tanh'(x) = 1 - tanh²(x)",
    range: '(-1, 1)',
    description: 'Zero-centered smooth nonlinearity; strong choice for shallow 2D decision boundaries.',
    forward(input, out) {
      for (let i = 0; i < input.length; i++) {
        out[i] = Math.tanh(input[i]);
      }
    },
    backward(_preAct, postAct, gradOut, gradIn) {
      for (let i = 0; i < postAct.length; i++) {
        const t = postAct[i];
        gradIn[i] = gradOut[i] * (1 - t * t);
      }
    },
  },
  softmax: {
    id: 'softmax',
    label: 'Softmax',
    formula: 'sᵢ(x) = e^(xᵢ - max(x)) / Σⱼ e^(xⱼ - max(x))',
    derivativeFormula: '∂sᵢ/∂xⱼ = sᵢ(δᵢⱼ - sⱼ)',
    range: '(0, 1), Σ = 1',
    description: 'Converts a logit vector into a normalized categorical probability distribution.',
    forward(input, out) {
      const n = input.length;
      if (n === 0) return;
      let maxVal = input[0];
      for (let i = 1; i < n; i++) {
        if (input[i] > maxVal) maxVal = input[i];
      }
      let sum = 0;
      for (let i = 0; i < n; i++) {
        const e = Math.exp(input[i] - maxVal);
        out[i] = e;
        sum += e;
      }
      const invSum = sum > 0 ? 1 / sum : 1 / n;
      for (let i = 0; i < n; i++) {
        out[i] *= invSum;
      }
    },
    backward(_preAct, postAct, gradOut, gradIn) {
      // Exact Jacobian-vector product: s_i * (g_i - sum_j s_j * g_j)
      let dot = 0;
      for (let j = 0; j < postAct.length; j++) {
        dot += postAct[j] * gradOut[j];
      }
      for (let i = 0; i < postAct.length; i++) {
        gradIn[i] = postAct[i] * (gradOut[i] - dot);
      }
    },
  },
  linear: {
    id: 'linear',
    label: 'Linear',
    formula: 'f(x) = x',
    derivativeFormula: "f'(x) = 1",
    range: '(-∞, ∞)',
    description: 'Identity pass-through; standard output activation for continuous regression.',
    forward(input, out) {
      out.set(input);
    },
    backward(_preAct, _postAct, gradOut, gradIn) {
      gradIn.set(gradOut);
    },
  },
};

export const ACTIVATION_LIST: ActivationSpec[] = Object.values(ACTIVATIONS);
