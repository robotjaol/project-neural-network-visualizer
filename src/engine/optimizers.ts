import type { LRScheduleType, OptimizerType, RegularizationType, TrainingConfig } from '../domain/types';

export interface OptimizerMeta {
  id: OptimizerType;
  label: string;
  formula: string;
  description: string;
}

export const OPTIMIZER_META: Record<OptimizerType, OptimizerMeta> = {
  sgd: {
    id: 'sgd',
    label: 'SGD',
    formula: 'θ ← θ - η · g',
    description: 'Stochastic gradient descent with fixed or scheduled learning rate.',
  },
  momentum: {
    id: 'momentum',
    label: 'Momentum',
    formula: 'v ← βv + g;  θ ← θ - η · v',
    description: 'Accumulates exponentially decaying velocity to damp oscillations.',
  },
  rmsprop: {
    id: 'rmsprop',
    label: 'RMSProp',
    formula: 's ← ρs + (1-ρ)g²;  θ ← θ - η · g / (√s + ε)',
    description: 'Scales step sizes inversely by moving root-mean-square gradient norm.',
  },
  adam: {
    id: 'adam',
    label: 'Adam',
    formula: 'm̂ = m/(1-β₁ᵗ), v̂ = v/(1-β₂ᵗ); θ ← θ - η·m̂/(√v̂+ε)',
    description: 'Adaptive Moment Estimation combining momentum with RMSProp bias correction.',
  },
};

export function computeScheduledLearningRate(
  epoch: number,
  config: Pick<TrainingConfig, 'learningRate' | 'lrSchedule' | 'lrDecayRate' | 'lrDecaySteps' | 'epochs'>
): number {
  const base = config.learningRate;
  const schedule: LRScheduleType = config.lrSchedule;
  if (schedule === 'constant') return base;
  if (schedule === 'step') {
    const steps = Math.max(1, config.lrDecaySteps);
    return base * Math.pow(config.lrDecayRate, Math.floor(epoch / steps));
  }
  if (schedule === 'exponential') {
    const steps = Math.max(1, config.lrDecaySteps);
    return base * Math.pow(config.lrDecayRate, epoch / steps);
  }
  // cosine annealing down to 2% of base LR
  const total = Math.max(1, config.epochs);
  const progress = Math.min(1, Math.max(0, epoch / total));
  const minLr = base * 0.02;
  return minLr + 0.5 * (base - minLr) * (1 + Math.cos(Math.PI * progress));
}

export class ParameterOptimizer {
  private firstMoment = new Map<string, Float64Array>();
  private secondMoment = new Map<string, Float64Array>();
  public stepCount = 0;

  reset(): void {
    this.firstMoment.clear();
    this.secondMoment.clear();
    this.stepCount = 0;
  }

  private ensureBuffer(map: Map<string, Float64Array>, key: string, length: number): Float64Array {
    let buf = map.get(key);
    if (!buf || buf.length !== length) {
      buf = new Float64Array(length);
      map.set(key, buf);
    }
    return buf;
  }

  beginStep(): void {
    this.stepCount += 1;
  }

  /**
   * Updates parameter buffer `param` in-place using accumulated gradient `grad`.
   * Applies optional L1/L2 regularization strictly to weights (not biases).
   */
  update(
    key: string,
    param: Float64Array,
    grad: Float64Array,
    learningRate: number,
    config: {
      optimizer: OptimizerType;
      beta1: number;
      beta2: number;
      momentum: number;
      rmsDecay: number;
      regularization: RegularizationType;
      regularizationRate: number;
      applyRegularization: boolean;
      layerL1?: number;
      layerL2?: number;
    }
  ): void {
    const n = param.length;
    const eps = 1e-8;
    const t = Math.max(1, this.stepCount);
    const l1Rate =
      config.applyRegularization
        ? (config.regularization === 'l1' ? config.regularizationRate : 0) + (config.layerL1 ?? 0)
        : 0;
    const l2Rate =
      config.applyRegularization
        ? (config.regularization === 'l2' ? config.regularizationRate : 0) + (config.layerL2 ?? 0)
        : 0;

    if (config.optimizer === 'sgd') {
      for (let i = 0; i < n; i++) {
        let g = grad[i];
        if (l1Rate > 0) g += l1Rate * (param[i] >= 0 ? 1 : -1);
        if (l2Rate > 0) g += l2Rate * param[i];
        param[i] -= learningRate * g;
      }
      return;
    }

    if (config.optimizer === 'momentum') {
      const v = this.ensureBuffer(this.firstMoment, key, n);
      const beta = config.momentum;
      for (let i = 0; i < n; i++) {
        let g = grad[i];
        if (l1Rate > 0) g += l1Rate * (param[i] >= 0 ? 1 : -1);
        if (l2Rate > 0) g += l2Rate * param[i];
        v[i] = beta * v[i] + g;
        param[i] -= learningRate * v[i];
      }
      return;
    }

    if (config.optimizer === 'rmsprop') {
      const s = this.ensureBuffer(this.secondMoment, key, n);
      const rho = config.rmsDecay;
      for (let i = 0; i < n; i++) {
        let g = grad[i];
        if (l1Rate > 0) g += l1Rate * (param[i] >= 0 ? 1 : -1);
        if (l2Rate > 0) g += l2Rate * param[i];
        s[i] = rho * s[i] + (1 - rho) * g * g;
        param[i] -= (learningRate * g) / (Math.sqrt(s[i]) + eps);
      }
      return;
    }

    // Adam
    const m = this.ensureBuffer(this.firstMoment, key, n);
    const v = this.ensureBuffer(this.secondMoment, key, n);
    const b1 = config.beta1;
    const b2 = config.beta2;
    const biasCorr1 = 1 - Math.pow(b1, t);
    const biasCorr2 = 1 - Math.pow(b2, t);
    for (let i = 0; i < n; i++) {
      let g = grad[i];
      if (l1Rate > 0) g += l1Rate * (param[i] >= 0 ? 1 : -1);
      if (l2Rate > 0) g += l2Rate * param[i];
      m[i] = b1 * m[i] + (1 - b1) * g;
      v[i] = b2 * v[i] + (1 - b2) * g * g;
      const mHat = m[i] / biasCorr1;
      const vHat = v[i] / biasCorr2;
      param[i] -= (learningRate * mHat) / (Math.sqrt(vHat) + eps);
    }
  }

  serialize(): Record<string, number[]> {
    const out: Record<string, number[]> = { __step: [this.stepCount] };
    this.firstMoment.forEach((arr, k) => {
      out[`m:${k}`] = Array.from(arr);
    });
    this.secondMoment.forEach((arr, k) => {
      out[`v:${k}`] = Array.from(arr);
    });
    return out;
  }

  deserialize(data?: Record<string, number[]>): void {
    this.reset();
    if (!data) return;
    if (data.__step && data.__step.length > 0) {
      this.stepCount = data.__step[0];
    }
    for (const [key, vals] of Object.entries(data)) {
      if (key.startsWith('m:')) {
        this.firstMoment.set(key.slice(2), Float64Array.from(vals));
      } else if (key.startsWith('v:')) {
        this.secondMoment.set(key.slice(2), Float64Array.from(vals));
      }
    }
  }
}
