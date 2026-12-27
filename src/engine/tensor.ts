import type { InitType, TensorShape } from '../domain/types';
import { SeededRandom } from './prng';

export function shapeSize(shape: TensorShape): number {
  if (!shape || shape.length === 0) return 0;
  let size = 1;
  for (let i = 0; i < shape.length; i++) {
    size *= shape[i];
  }
  return size;
}

export function shapesEqual(a?: TensorShape, b?: TensorShape): boolean {
  if (!a || !b || a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) {
    if (a[i] !== b[i]) return false;
  }
  return true;
}

export function formatShape(shape?: TensorShape): string {
  if (!shape || shape.length === 0) return '—';
  return `[${shape.join('×')}]`;
}

export function initArray(
  length: number,
  fanIn: number,
  fanOut: number,
  strategy: InitType,
  rng: SeededRandom
): Float64Array {
  const arr = new Float64Array(length);
  if (strategy === 'zeros') {
    return arr;
  }
  if (strategy === 'xavier') {
    const limit = Math.sqrt(6 / Math.max(1, fanIn + fanOut));
    for (let i = 0; i < length; i++) {
      arr[i] = rng.range(-limit, limit);
    }
    return arr;
  }
  if (strategy === 'he') {
    const std = Math.sqrt(2 / Math.max(1, fanIn));
    for (let i = 0; i < length; i++) {
      arr[i] = rng.gaussian(0, std);
    }
    return arr;
  }
  if (strategy === 'normal') {
    for (let i = 0; i < length; i++) {
      arr[i] = rng.gaussian(0, 0.25);
    }
    return arr;
  }
  // uniform
  for (let i = 0; i < length; i++) {
    arr[i] = rng.range(-0.5, 0.5);
  }
  return arr;
}

export function isFiniteArray(arr: Float64Array): boolean {
  for (let i = 0; i < arr.length; i++) {
    if (!Number.isFinite(arr[i])) return false;
  }
  return true;
}

export function arrayStats(arr: Float64Array): {
  mean: number;
  std: number;
  min: number;
  max: number;
  meanAbs: number;
  maxAbs: number;
} {
  const n = arr.length;
  if (n === 0) {
    return { mean: 0, std: 0, min: 0, max: 0, meanAbs: 0, maxAbs: 0 };
  }
  let sum = 0;
  let absSum = 0;
  let maxAbs = 0;
  let min = arr[0];
  let max = arr[0];
  for (let i = 0; i < n; i++) {
    const v = arr[i];
    sum += v;
    const av = Math.abs(v);
    absSum += av;
    if (av > maxAbs) maxAbs = av;
    if (v < min) min = v;
    if (v > max) max = v;
  }
  const mean = sum / n;
  let varSum = 0;
  for (let i = 0; i < n; i++) {
    const d = arr[i] - mean;
    varSum += d * d;
  }
  return {
    mean,
    std: Math.sqrt(varSum / n),
    min,
    max,
    meanAbs: absSum / n,
    maxAbs,
  };
}

export function clampValue(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}
