import type {
  ExperimentRecord,
  WorkspaceId,
} from '../domain/types';
import { SCHEMA_VERSION } from '../domain/config';

export interface ConfigDiffItem {
  category: 'Architecture' | 'Dataset' | 'Training';
  field: string;
  left: string;
  right: string;
}

export function createExperimentId(): string {
  return `exp_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 7)}`;
}

export function duplicateExperiment(exp: ExperimentRecord, nameSuffix = 'Copy'): ExperimentRecord {
  return {
    ...exp,
    id: createExperimentId(),
    name: `${exp.name} (${nameSuffix})`,
    parentId: exp.id,
    createdAt: new Date().toISOString(),
    graph: JSON.parse(JSON.stringify(exp.graph)),
    datasetConfig: JSON.parse(JSON.stringify(exp.datasetConfig)),
    trainingConfig: JSON.parse(JSON.stringify(exp.trainingConfig)),
    history: exp.history.map((h) => ({ ...h })),
    finalMetrics: exp.finalMetrics ? { ...exp.finalMetrics } : null,
    evaluation: exp.evaluation ? JSON.parse(JSON.stringify(exp.evaluation)) : undefined,
    modelState: exp.modelState ? JSON.parse(JSON.stringify(exp.modelState)) : undefined,
    schemaVersion: SCHEMA_VERSION,
  };
}

export function diffExperiments(a: ExperimentRecord, b: ExperimentRecord): ConfigDiffItem[] {
  const diffs: ConfigDiffItem[] = [];

  const archA = a.graph.nodes
    .map((n) => `${n.type}${n.params.units ? `(${n.params.units})` : ''}${n.params.activation ? `[${n.params.activation}]` : ''}`)
    .join(' → ');
  const archB = b.graph.nodes
    .map((n) => `${n.type}${n.params.units ? `(${n.params.units})` : ''}${n.params.activation ? `[${n.params.activation}]` : ''}`)
    .join(' → ');
  if (archA !== archB) {
    diffs.push({ category: 'Architecture', field: 'Topology', left: archA, right: archB });
  }
  if (a.graph.nodes.length !== b.graph.nodes.length) {
    diffs.push({
      category: 'Architecture',
      field: 'Layer count',
      left: String(a.graph.nodes.length),
      right: String(b.graph.nodes.length),
    });
  }

  const dsFields: [keyof ExperimentRecord['datasetConfig'], string][] = [
    ['name', 'Dataset'],
    ['sampleCount', 'Samples'],
    ['noise', 'Noise'],
    ['numClasses', 'Classes'],
    ['normalization', 'Normalization'],
    ['seed', 'Data seed'],
  ];
  for (const [k, label] of dsFields) {
    const lv = String(a.datasetConfig[k] ?? '—');
    const rv = String(b.datasetConfig[k] ?? '—');
    if (lv !== rv) diffs.push({ category: 'Dataset', field: label, left: lv, right: rv });
  }
  const fA = a.datasetConfig.features.join(', ');
  const fB = b.datasetConfig.features.join(', ');
  if (fA !== fB) diffs.push({ category: 'Dataset', field: 'Features', left: fA, right: fB });

  const trFields: [keyof ExperimentRecord['trainingConfig'], string][] = [
    ['optimizer', 'Optimizer'],
    ['learningRate', 'Learning rate'],
    ['batchSize', 'Batch size'],
    ['epochs', 'Target epochs'],
    ['loss', 'Loss'],
    ['regularization', 'Regularization'],
    ['regularizationRate', 'Reg rate'],
    ['lrSchedule', 'LR schedule'],
    ['seed', 'Train seed'],
  ];
  for (const [k, label] of trFields) {
    const lv = String(a.trainingConfig[k] ?? '—');
    const rv = String(b.trainingConfig[k] ?? '—');
    if (lv !== rv) diffs.push({ category: 'Training', field: label, left: lv, right: rv });
  }

  return diffs;
}

export function buildWorkspaceHash(workspace: WorkspaceId, experimentId?: string): string {
  const params = new URLSearchParams();
  params.set('view', workspace);
  if (experimentId) params.set('exp', experimentId);
  return `#${params.toString()}`;
}

export function parseWorkspaceHash(): { workspace: WorkspaceId | null; experimentId: string | null } {
  if (typeof window === 'undefined') return { workspace: null, experimentId: null };
  const raw = window.location.hash.replace(/^#/, '');
  if (!raw) return { workspace: null, experimentId: null };
  const params = new URLSearchParams(raw);
  const view = params.get('view') as WorkspaceId | null;
  const validViews: WorkspaceId[] = [
    'playground',
    'architecture',
    'datasets',
    'training',
    'weights',
    'experiments',
    'docs',
  ];
  return {
    workspace: view && validViews.includes(view) ? view : null,
    experimentId: params.get('exp'),
  };
}
