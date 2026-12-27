import type { LossType } from '../domain/types';

export interface LossSpec {
  id: LossType;
  label: string;
  formula: string;
  description: string;
  compute: (predicted: Float64Array, target: Float64Array) => number;
  gradient: (predicted: Float64Array, target: Float64Array, outGrad: Float64Array) => void;
}

const EPS = 1e-12;

export const LOSSES: Record<LossType, LossSpec> = {
  mse: {
    id: 'mse',
    label: 'Mean Squared Error',
    formula: 'L = (1/n) Σ (ŷᵢ - yᵢ)²',
    description: 'Penalizes squared residual error; standard objective for regression.',
    compute(predicted, target) {
      const n = Math.min(predicted.length, target.length);
      if (n === 0) return 0;
      let sum = 0;
      for (let i = 0; i < n; i++) {
        const d = predicted[i] - target[i];
        sum += d * d;
      }
      return sum / n;
    },
    gradient(predicted, target, outGrad) {
      const n = Math.min(predicted.length, target.length);
      const scale = n > 0 ? 2 / n : 0;
      for (let i = 0; i < n; i++) {
        outGrad[i] = scale * (predicted[i] - target[i]);
      }
    },
  },
  binary_crossentropy: {
    id: 'binary_crossentropy',
    label: 'Binary Cross-Entropy',
    formula: 'L = -(1/n) Σ [yᵢ log(ŷᵢ) + (1 - yᵢ) log(1 - ŷᵢ)]',
    description: 'Log-likelihood loss for binary probability outputs in (0, 1).',
    compute(predicted, target) {
      const n = Math.min(predicted.length, target.length);
      if (n === 0) return 0;
      let sum = 0;
      for (let i = 0; i < n; i++) {
        const p = Math.max(EPS, Math.min(1 - EPS, predicted[i]));
        const y = target[i];
        sum -= y * Math.log(p) + (1 - y) * Math.log(1 - p);
      }
      return sum / n;
    },
    gradient(predicted, target, outGrad) {
      const n = Math.min(predicted.length, target.length);
      const scale = n > 0 ? 1 / n : 0;
      for (let i = 0; i < n; i++) {
        const p = Math.max(EPS, Math.min(1 - EPS, predicted[i]));
        const y = target[i];
        outGrad[i] = scale * ((p - y) / (p * (1 - p)));
      }
    },
  },
  categorical_crossentropy: {
    id: 'categorical_crossentropy',
    label: 'Categorical Cross-Entropy',
    formula: 'L = -Σ yᵢ log(ŷᵢ)',
    description: 'Cross-entropy over mutually exclusive one-hot class distributions.',
    compute(predicted, target) {
      const n = Math.min(predicted.length, target.length);
      let sum = 0;
      for (let i = 0; i < n; i++) {
        const p = Math.max(EPS, Math.min(1 - EPS, predicted[i]));
        sum -= target[i] * Math.log(p);
      }
      return sum;
    },
    gradient(predicted, target, outGrad) {
      const n = Math.min(predicted.length, target.length);
      for (let i = 0; i < n; i++) {
        const p = Math.max(EPS, Math.min(1 - EPS, predicted[i]));
        outGrad[i] = target[i] !== 0 ? -target[i] / p : 0;
      }
    },
  },
};

export const LOSS_LIST: LossSpec[] = Object.values(LOSSES);
