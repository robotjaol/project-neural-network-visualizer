import type {
  DatasetConfig,
  DatasetSplit,
  DatasetStats,
  FeatureTransformId,
  NormalizationType,
  SamplePoint,
  TaskType,
} from '../domain/types';
import {
  DATASET_PRESET_META,
  FEATURE_TRANSFORM_META,
  PERFORMANCE_LIMITS,
} from '../domain/config';
import { SeededRandom } from '../engine/prng';

export function transformFeatures2D(
  x1: number,
  x2: number,
  features: FeatureTransformId[]
): Float64Array {
  const active = features.length > 0 ? features : (['x1', 'x2'] as FeatureTransformId[]);
  const out = new Float64Array(active.length);
  for (let i = 0; i < active.length; i++) {
    out[i] = FEATURE_TRANSFORM_META[active[i]].compute(x1, x2);
  }
  return out;
}

function generateRawSamples(config: DatasetConfig, rng: SeededRandom): {
  rawPoints: { rawX: number[]; label: number; spatialShape?: number[] }[];
  task: TaskType;
  outputDim: number;
  inputShape: number[];
} {
  const n = Math.max(
    PERFORMANCE_LIMITS.minSamples,
    Math.min(PERFORMANCE_LIMITS.maxSamples, Math.round(config.sampleCount))
  );
  const noise = Math.max(0, Math.min(0.8, config.noise));
  const rawPoints: { rawX: number[]; label: number; spatialShape?: number[] }[] = [];

  if (config.customCsvData && config.customCsvData.rows.length > 0) {
    const { rows, task } = config.customCsvData;
    const cols = rows[0].length;
    const featDim = Math.max(1, cols - 1);
    const labelSet = new Set<number>();
    for (const row of rows) {
      const lbl = row[cols - 1];
      labelSet.add(lbl);
      rawPoints.push({ rawX: row.slice(0, featDim), label: lbl });
    }
    const outputDim = task === 'multiclass' ? Math.max(2, labelSet.size) : 1;
    return { rawPoints, task, outputDim, inputShape: [featDim] };
  }

  const preset = config.id;

  if (preset === 'spatial_grid') {
    const size = config.spatialSize ?? 6;
    const half = Math.floor(n / 2);
    for (let i = 0; i < n; i++) {
      const isCross = i >= half;
      const patch = new Array(size * size).fill(0);
      if (isCross) {
        const mid = Math.floor(size / 2);
        const shift = rng.next() > 0.65 ? (rng.next() > 0.5 ? -1 : 0) : 0;
        const c = Math.max(1, Math.min(size - 2, mid + shift));
        for (let r = 0; r < size; r++) {
          patch[r * size + c] = 1;
          patch[c * size + r] = 1;
        }
      } else {
        const isHoriz = rng.next() > 0.5;
        const offset = Math.floor(rng.next() * 2);
        for (let r = 0; r < size; r++) {
          for (let c = 0; c < size; c++) {
            const stripe = isHoriz ? (r + offset) % 2 === 0 : (c + offset) % 2 === 0;
            patch[r * size + c] = stripe ? 1 : 0;
          }
        }
      }
      for (let p = 0; p < patch.length; p++) {
        patch[p] = Math.max(0, Math.min(1, patch[p] + rng.gaussian(0, noise * 0.9)));
      }
      rawPoints.push({ rawX: patch, label: isCross ? 1 : 0, spatialShape: [size, size, 1] });
    }
    return { rawPoints, task: 'binary', outputDim: 1, inputShape: [size, size, 1] };
  }

  if (preset === 'circle') {
    const balance = config.classBalance ?? 0.5;
    const innerCount = Math.round(n * balance);
    const outerCount = n - innerCount;
    for (let i = 0; i < innerCount; i++) {
      const r = rng.range(0, 1.85);
      const angle = rng.range(0, Math.PI * 2);
      const x1 = r * Math.cos(angle) + rng.gaussian(0, noise * 1.4);
      const x2 = r * Math.sin(angle) + rng.gaussian(0, noise * 1.4);
      rawPoints.push({ rawX: [x1, x2], label: 1 });
    }
    for (let i = 0; i < outerCount; i++) {
      const r = rng.range(2.65, 4.2);
      const angle = rng.range(0, Math.PI * 2);
      const x1 = r * Math.cos(angle) + rng.gaussian(0, noise * 1.4);
      const x2 = r * Math.sin(angle) + rng.gaussian(0, noise * 1.4);
      rawPoints.push({ rawX: [x1, x2], label: 0 });
    }
    return { rawPoints, task: 'binary', outputDim: 1, inputShape: [Math.max(1, config.features.length)] };
  }

  if (preset === 'xor') {
    const pad = 0.25;
    for (let i = 0; i < n; i++) {
      let x1 = rng.range(-4, 4);
      let x2 = rng.range(-4, 4);
      if (Math.abs(x1) < pad) x1 = x1 >= 0 ? pad : -pad;
      if (Math.abs(x2) < pad) x2 = x2 >= 0 ? pad : -pad;
      const label = x1 * x2 > 0 ? 1 : 0;
      rawPoints.push({
        rawX: [x1 + rng.gaussian(0, noise * 1.8), x2 + rng.gaussian(0, noise * 1.8)],
        label,
      });
    }
    return { rawPoints, task: 'binary', outputDim: 1, inputShape: [Math.max(1, config.features.length)] };
  }

  if (preset === 'spiral') {
    const k = Math.max(2, Math.min(4, config.numClasses));
    const perClass = Math.floor(n / k);
    for (let c = 0; c < k; c++) {
      const count = c === k - 1 ? n - perClass * (k - 1) : perClass;
      const phase = (c * 2 * Math.PI) / k;
      for (let i = 0; i < count; i++) {
        const frac = i / Math.max(1, count - 1);
        const r = (frac * 3.8) + 0.25;
        const theta = 1.75 * frac * 2 * Math.PI + phase;
        const x1 = r * Math.sin(theta) + rng.gaussian(0, noise * 1.25);
        const x2 = r * Math.cos(theta) + rng.gaussian(0, noise * 1.25);
        rawPoints.push({ rawX: [x1, x2], label: c });
      }
    }
    const task: TaskType = k > 2 ? 'multiclass' : 'binary';
    return { rawPoints, task, outputDim: task === 'multiclass' ? k : 1, inputShape: [Math.max(1, config.features.length)] };
  }

  if (preset === 'gaussian') {
    const k = Math.max(2, Math.min(4, config.numClasses));
    const centers: [number, number][] =
      k === 2
        ? [
            [-1.9, -1.5],
            [1.9, 1.5],
          ]
        : k === 3
          ? [
              [0, 2.3],
              [-2.2, -1.5],
              [2.2, -1.5],
            ]
          : [
              [-2.1, 2.1],
              [2.1, 2.1],
              [-2.1, -2.1],
              [2.1, -2.1],
            ];
    const perClass = Math.floor(n / k);
    for (let c = 0; c < k; c++) {
      const count = c === k - 1 ? n - perClass * (k - 1) : perClass;
      const [cx, cy] = centers[c];
      const std = 0.75 + noise * 2.2;
      for (let i = 0; i < count; i++) {
        rawPoints.push({
          rawX: [cx + rng.gaussian(0, std), cy + rng.gaussian(0, std)],
          label: c,
        });
      }
    }
    const task: TaskType = k > 2 ? 'multiclass' : 'binary';
    return { rawPoints, task, outputDim: task === 'multiclass' ? k : 1, inputShape: [Math.max(1, config.features.length)] };
  }

  if (preset === 'moons') {
    const half = Math.floor(n / 2);
    for (let i = 0; i < half; i++) {
      const angle = (i / Math.max(1, half - 1)) * Math.PI;
      const x1 = Math.cos(angle) * 2.4 - 0.8 + rng.gaussian(0, noise * 1.4);
      const x2 = Math.sin(angle) * 2.4 - 0.5 + rng.gaussian(0, noise * 1.4);
      rawPoints.push({ rawX: [x1, x2], label: 0 });
    }
    for (let i = 0; i < n - half; i++) {
      const angle = (i / Math.max(1, n - half - 1)) * Math.PI;
      const x1 = 1.6 - Math.cos(angle) * 2.4 + rng.gaussian(0, noise * 1.4);
      const x2 = 0.5 - Math.sin(angle) * 2.4 + rng.gaussian(0, noise * 1.4);
      rawPoints.push({ rawX: [x1, x2], label: 1 });
    }
    return { rawPoints, task: 'binary', outputDim: 1, inputShape: [Math.max(1, config.features.length)] };
  }

  if (preset === 'linear') {
    const half = Math.floor(n / 2);
    for (let i = 0; i < n; i++) {
      const label = i < half ? 0 : 1;
      const d = label === 1 ? rng.range(0.55, 3.6) : rng.range(-3.6, -0.55);
      const perp = rng.range(-3.4, 3.4);
      const x1 = d * 0.72 + perp * 0.69 + rng.gaussian(0, noise * 1.6);
      const x2 = d * 0.69 - perp * 0.72 + rng.gaussian(0, noise * 1.6);
      rawPoints.push({ rawX: [x1, x2], label });
    }
    return { rawPoints, task: 'binary', outputDim: 1, inputShape: [Math.max(1, config.features.length)] };
  }

  // regression_wave
  for (let i = 0; i < n; i++) {
    const x1 = rng.range(-3.8, 3.8);
    const x2 = rng.range(-3.8, 3.8);
    const target =
      Math.sin(x1 * 0.85) * Math.cos(x2 * 0.65) +
      0.18 * (x1 * 0.25 - x2 * 0.15) +
      rng.gaussian(0, noise * 0.65);
    rawPoints.push({ rawX: [x1, x2], label: target });
  }
  return { rawPoints, task: 'regression', outputDim: 1, inputShape: [Math.max(1, config.features.length)] };
}

export function applyNormalization(
  points: Float64Array[],
  mode: NormalizationType,
  trainIndices: Set<number>
): { means: number[]; stds: number[]; mins: number[]; maxs: number[] } {
  const dim = points[0]?.length ?? 0;
  const means = new Array(dim).fill(0);
  const stds = new Array(dim).fill(1);
  const mins = new Array(dim).fill(0);
  const maxs = new Array(dim).fill(1);
  if (points.length === 0 || dim === 0) return { means, stds, mins, maxs };

  const trainPts = points.filter((_, idx) => trainIndices.has(idx));
  const ref = trainPts.length > 0 ? trainPts : points;

  for (let d = 0; d < dim; d++) {
    let sum = 0;
    let mn = ref[0][d];
    let mx = ref[0][d];
    for (let i = 0; i < ref.length; i++) {
      const v = ref[i][d];
      sum += v;
      if (v < mn) mn = v;
      if (v > mx) mx = v;
    }
    const mean = sum / ref.length;
    let sq = 0;
    for (let i = 0; i < ref.length; i++) {
      const diff = ref[i][d] - mean;
      sq += diff * diff;
    }
    const std = Math.sqrt(sq / ref.length) || 1;
    means[d] = mean;
    stds[d] = std;
    mins[d] = mn;
    maxs[d] = mx;
  }

  if (mode === 'zscore') {
    for (const pt of points) {
      for (let d = 0; d < dim; d++) {
        pt[d] = (pt[d] - means[d]) / (stds[d] > 1e-8 ? stds[d] : 1);
      }
    }
  } else if (mode === 'minmax') {
    for (const pt of points) {
      for (let d = 0; d < dim; d++) {
        const range = maxs[d] - mins[d];
        pt[d] = range > 1e-8 ? ((pt[d] - mins[d]) / range) * 2 - 1 : 0;
      }
    }
  }
  return { means, stds, mins, maxs };
}

export function generateDataset(config: DatasetConfig): DatasetSplit {
  const rng = new SeededRandom(config.seed);
  const { rawPoints, task, outputDim, inputShape } = generateRawSamples(config, rng);
  const shuffled = rng.shuffle(rawPoints);

  const isSpatial = inputShape.length === 3;
  const featureArrays = shuffled.map((pt) =>
    isSpatial || config.customCsvData
      ? Float64Array.from(pt.rawX)
      : transformFeatures2D(pt.rawX[0], pt.rawX[1], config.features)
  );

  const trainEnd = Math.max(1, Math.floor(shuffled.length * config.trainRatio));
  const valEnd = Math.min(
    shuffled.length,
    trainEnd + Math.floor(shuffled.length * config.valRatio)
  );

  const trainIndexSet = new Set<number>();
  for (let i = 0; i < trainEnd; i++) trainIndexSet.add(i);

  const normStats = applyNormalization(featureArrays, config.normalization, trainIndexSet);

  const classCounts = new Array(task === 'regression' ? 1 : Math.max(2, outputDim === 1 ? 2 : outputDim)).fill(0);
  const all: SamplePoint[] = [];
  const train: SamplePoint[] = [];
  const val: SamplePoint[] = [];
  const test: SamplePoint[] = [];

  for (let i = 0; i < shuffled.length; i++) {
    const raw = shuffled[i];
    const split: SamplePoint['split'] = i < trainEnd ? 'train' : i < valEnd ? 'val' : 'test';
    const target = new Float64Array(outputDim);
    if (task === 'regression') {
      target[0] = raw.label;
      classCounts[0] += 1;
    } else if (task === 'binary') {
      const c = raw.label >= 0.5 ? 1 : 0;
      target[0] = c;
      classCounts[c] = (classCounts[c] ?? 0) + 1;
    } else {
      const c = Math.max(0, Math.min(outputDim - 1, Math.round(raw.label)));
      target[c] = 1;
      classCounts[c] = (classCounts[c] ?? 0) + 1;
    }

    const pt: SamplePoint = {
      rawX: raw.rawX,
      features: featureArrays[i],
      label: raw.label,
      target,
      split,
      spatialShape: raw.spatialShape,
    };
    all.push(pt);
    if (split === 'train') train.push(pt);
    else if (split === 'val') val.push(pt);
    else test.push(pt);
  }

  const stats: DatasetStats = {
    featureMeans: normStats.means,
    featureStds: normStats.stds,
    featureMins: normStats.mins,
    featureMaxs: normStats.maxs,
    classCounts,
    trainCount: train.length,
    valCount: val.length,
    testCount: test.length,
    inputShape,
    outputDim,
    task,
  };

  return {
    train,
    val,
    test,
    all,
    stats,
    config: {
      ...config,
      name: config.customCsvData ? config.name : DATASET_PRESET_META[config.id].name,
    },
  };
}

/**
 * Helper to transform a single raw 2D coordinate using the dataset's exact
 * feature transforms and normalization stats (for decision boundary rendering).
 */
export function encodeQueryPoint2D(
  x1: number,
  x2: number,
  config: DatasetConfig,
  stats: DatasetStats
): Float64Array {
  const vec = transformFeatures2D(x1, x2, config.features);
  if (config.normalization === 'zscore') {
    for (let d = 0; d < vec.length; d++) {
      const std = stats.featureStds[d] > 1e-8 ? stats.featureStds[d] : 1;
      vec[d] = (vec[d] - stats.featureMeans[d]) / std;
    }
  } else if (config.normalization === 'minmax') {
    for (let d = 0; d < vec.length; d++) {
      const range = stats.featureMaxs[d] - stats.featureMins[d];
      vec[d] = range > 1e-8 ? ((vec[d] - stats.featureMins[d]) / range) * 2 - 1 : 0;
    }
  }
  return vec;
}

/**
 * Parses a user-uploaded CSV into numeric rows (last column = label/target).
 */
export function parseCsvDataset(csvText: string): {
  headers: string[];
  rows: number[][];
  task: TaskType;
  error?: string;
} {
  const lines = csvText
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter((l) => l.length > 0);
  if (lines.length < 10) {
    return { headers: [], rows: [], task: 'binary', error: 'CSV must contain at least 10 rows.' };
  }

  const firstTokens = lines[0].split(',').map((t) => t.trim());
  const hasHeader = firstTokens.some((t) => Number.isNaN(Number(t)));
  const headers = hasHeader
    ? firstTokens
    : firstTokens.map((_, i) => (i === firstTokens.length - 1 ? 'target' : `f${i + 1}`));
  const startIdx = hasHeader ? 1 : 0;

  const rows: number[][] = [];
  for (let i = startIdx; i < lines.length && rows.length < PERFORMANCE_LIMITS.maxSamples; i++) {
    const parts = lines[i].split(',').map((t) => Number(t.trim()));
    if (parts.length !== headers.length || parts.some((v) => !Number.isFinite(v))) continue;
    rows.push(parts);
  }

  if (rows.length < 10) {
    return { headers: [], rows: [], task: 'binary', error: 'Could not parse at least 10 valid numeric rows.' };
  }

  const uniqueLabels = new Set(rows.map((r) => r[r.length - 1]));
  const allIntegers = Array.from(uniqueLabels).every((v) => Number.isInteger(v) && v >= 0);
  const task: TaskType =
    allIntegers && uniqueLabels.size === 2
      ? 'binary'
      : allIntegers && uniqueLabels.size > 2 && uniqueLabels.size <= 8
        ? 'multiclass'
        : 'regression';

  return { headers, rows, task };
}
