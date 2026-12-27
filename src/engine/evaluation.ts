import type {
  ConfusionMatrixResult,
  DatasetSplit,
  EvaluationResult,
  LossType,
  PredictionRecord,
  RegressionMetricsResult,
  SamplePoint,
} from '../domain/types';
import { NeuralNetwork } from './model';
import { shapeSize } from './tensor';

export function computeConfusionMatrix(
  records: PredictionRecord[],
  numClasses: number
): ConfusionMatrixResult {
  const k = Math.max(2, numClasses);
  const labels = Array.from({ length: k }, (_, i) => `Class ${i}`);
  const matrix: number[][] = Array.from({ length: k }, () => new Array(k).fill(0));

  for (const r of records) {
    const a = Math.max(0, Math.min(k - 1, Math.round(r.actual)));
    const p = Math.max(0, Math.min(k - 1, Math.round(r.predicted)));
    matrix[a][p] += 1;
  }

  let totalCorrect = 0;
  let macroP = 0;
  let macroR = 0;
  let macroF1 = 0;

  const perClass = labels.map((label, c) => {
    const tp = matrix[c][c];
    totalCorrect += tp;
    let fp = 0;
    let fn = 0;
    for (let i = 0; i < k; i++) {
      if (i !== c) {
        fp += matrix[i][c];
        fn += matrix[c][i];
      }
    }
    const support = tp + fn;
    const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
    const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
    const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;
    macroP += precision;
    macroR += recall;
    macroF1 += f1;
    return { label, precision, recall, f1, support };
  });

  const total = records.length;
  return {
    labels,
    matrix,
    perClass,
    accuracy: total > 0 ? totalCorrect / total : 0,
    macroPrecision: macroP / k,
    macroRecall: macroR / k,
    macroF1: macroF1 / k,
  };
}

export function computeRegressionMetrics(records: PredictionRecord[]): RegressionMetricsResult {
  if (records.length === 0) return { mse: 0, rmse: 0, mae: 0, r2: 0 };
  let sqErr = 0;
  let absErr = 0;
  let sumY = 0;
  for (const r of records) {
    const err = r.predicted - r.actual;
    sqErr += err * err;
    absErr += Math.abs(err);
    sumY += r.actual;
  }
  const mse = sqErr / records.length;
  const rmse = Math.sqrt(mse);
  const mae = absErr / records.length;
  const meanY = sumY / records.length;
  let ssTot = 0;
  for (const r of records) {
    const d = r.actual - meanY;
    ssTot += d * d;
  }
  const r2 = ssTot > 1e-12 ? 1 - sqErr / ssTot : 0;
  return { mse, rmse, mae, r2 };
}

export function evaluateModel(
  model: NeuralNetwork,
  dataset: DatasetSplit,
  lossType: LossType,
  split: 'train' | 'val' | 'test' = 'test'
): EvaluationResult {
  const samples: SamplePoint[] =
    split === 'train'
      ? dataset.train
      : split === 'val'
        ? dataset.val
        : dataset.test.length > 0
          ? dataset.test
          : dataset.val.length > 0
            ? dataset.val
            : dataset.train;

  const task = model.graph.task;
  const inDim = shapeSize(model.summary.inputShape);
  const outDim = shapeSize(model.summary.outputShape);

  const batchX = new Float64Array(samples.length * inDim);
  const batchY = new Float64Array(samples.length * outDim);
  for (let n = 0; n < samples.length; n++) {
    batchX.set(samples[n].features.subarray(0, inDim), n * inDim);
    batchY.set(samples[n].target.subarray(0, outDim), n * outDim);
  }

  const { loss, output } =
    samples.length > 0
      ? model.computeLossAndGrad(batchX, batchY, samples.length, lossType, false)
      : { loss: 0, output: new Float64Array(0) };

  const predictions: PredictionRecord[] = samples.map((pt, idx) => {
    const off = idx * outDim;
    if (task === 'regression') {
      const pred = output[off] ?? 0;
      const actual = pt.target[0] ?? 0;
      return {
        index: idx,
        rawX: pt.rawX.slice(0, 4),
        actual,
        predicted: pred,
        error: pred - actual,
        correct: Math.abs(pred - actual) < 0.25,
        split,
      };
    }

    if (task === 'binary') {
      const prob = output[off] ?? 0.5;
      const predClass = prob >= 0.5 ? 1 : 0;
      const actual = pt.label >= 0.5 ? 1 : 0;
      return {
        index: idx,
        rawX: pt.rawX.slice(0, 4),
        actual,
        predicted: predClass,
        probabilities: [1 - prob, prob],
        error: Math.abs(prob - actual),
        correct: predClass === actual,
        split,
      };
    }

    const probs = Array.from(output.subarray(off, off + outDim));
    let bestC = 0;
    let bestP = probs[0] ?? 0;
    for (let c = 1; c < probs.length; c++) {
      if (probs[c] > bestP) {
        bestP = probs[c];
        bestC = c;
      }
    }
    const actual = pt.label;
    return {
      index: idx,
      rawX: pt.rawX.slice(0, 4),
      actual,
      predicted: bestC,
      probabilities: probs,
      error: 1 - (probs[actual] ?? 0),
      correct: bestC === actual,
      split,
    };
  });

  const trainEval = model.evaluateSplit(dataset.train, lossType);
  const valSamples = dataset.val.length > 0 ? dataset.val : dataset.test;
  const valEval = model.evaluateSplit(valSamples, lossType);

  let diagnosis: EvaluationResult['trainVsValGap']['diagnosis'] = 'well_fit';
  let summary = 'Training and validation performance are closely aligned.';
  if (samples.length < 10 || dataset.train.length < 10) {
    diagnosis = 'insufficient_data';
    summary = 'Add more samples for reliable generalization diagnostics.';
  } else if (trainEval.acc - valEval.acc > 0.12 || valEval.loss - trainEval.loss > 0.2) {
    diagnosis = 'overfitting';
    summary = 'Model performs noticeably better on training data. Try Dropout, L2 decay, or fewer parameters.';
  } else if (trainEval.acc < 0.7 && valEval.acc < 0.7) {
    diagnosis = 'underfitting';
    summary = 'Both training and validation scores are low. Try more epochs, hidden units, or feature transforms.';
  }

  return {
    task,
    split,
    sampleCount: samples.length,
    loss,
    confusion:
      task === 'regression'
        ? undefined
        : computeConfusionMatrix(predictions, task === 'binary' ? 2 : dataset.stats.outputDim),
    regression: task === 'regression' ? computeRegressionMetrics(predictions) : undefined,
    predictions,
    trainVsValGap: {
      trainLoss: trainEval.loss,
      valLoss: valEval.loss,
      trainMetric: trainEval.acc,
      valMetric: valEval.acc,
      diagnosis,
      summary,
    },
  };
}
