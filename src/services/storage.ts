import type {
  ComputationalGraph,
  DatasetConfig,
  ExperimentRecord,
  TrainingConfig,
} from '../domain/types';
import { DEFAULT_TRAINING_CONFIG, SCHEMA_VERSION, PERFORMANCE_LIMITS } from '../domain/config';

const KEYS = {
  experiments: 'tensorfield:experiments:v2',
  workspace: 'tensorfield:workspace:v2',
  theme: 'tensorfield:theme:v1',
  tutorialSeen: 'tensorfield:tutorial-seen:v1',
} as const;

export interface PersistedWorkspace {
  schemaVersion: number;
  graph: ComputationalGraph;
  datasetConfig: DatasetConfig;
  trainingConfig: TrainingConfig;
  savedAt: string;
}

export function loadExperiments(): ExperimentRecord[] {
  try {
    const raw = localStorage.getItem(KEYS.experiments);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return parsed.filter(
      (item): item is ExperimentRecord =>
        item &&
        typeof item.id === 'string' &&
        typeof item.name === 'string' &&
        item.graph &&
        Array.isArray(item.graph.nodes)
    );
  } catch {
    return [];
  }
}

export function saveExperiments(experiments: ExperimentRecord[]): boolean {
  try {
    const capped = experiments.slice(0, PERFORMANCE_LIMITS.maxStorageExperiments);
    localStorage.setItem(KEYS.experiments, JSON.stringify(capped));
    return true;
  } catch {
    // Retry without bulky serialized model states if quota exceeded
    try {
      const lean = experiments.slice(0, 20).map((e) => ({ ...e, modelState: undefined }));
      localStorage.setItem(KEYS.experiments, JSON.stringify(lean));
      return true;
    } catch {
      return false;
    }
  }
}

export function loadWorkspaceState(): PersistedWorkspace | null {
  try {
    const raw = localStorage.getItem(KEYS.workspace);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as PersistedWorkspace;
    if (!parsed || parsed.schemaVersion !== SCHEMA_VERSION || !parsed.graph || !parsed.datasetConfig) {
      return null;
    }
    return {
      ...parsed,
      trainingConfig: {
        ...DEFAULT_TRAINING_CONFIG,
        ...parsed.trainingConfig,
      },
    };
  } catch {
    return null;
  }
}

export function saveWorkspaceState(
  graph: ComputationalGraph,
  datasetConfig: DatasetConfig,
  trainingConfig: TrainingConfig
): void {
  try {
    const payload: PersistedWorkspace = {
      schemaVersion: SCHEMA_VERSION,
      graph,
      datasetConfig,
      trainingConfig,
      savedAt: new Date().toISOString(),
    };
    localStorage.setItem(KEYS.workspace, JSON.stringify(payload));
  } catch {
    // Ignore storage quota errors silently
  }
}

export function loadTheme(): 'light' | 'dark' {
  try {
    const saved = localStorage.getItem(KEYS.theme);
    if (saved === 'dark' || saved === 'light') return saved;
  } catch {
    // ignore
  }
  return 'light';
}

export function saveTheme(theme: 'light' | 'dark'): void {
  try {
    localStorage.setItem(KEYS.theme, theme);
  } catch {
    // ignore
  }
}

export function hasSeenTutorial(): boolean {
  try {
    return localStorage.getItem(KEYS.tutorialSeen) === 'true';
  } catch {
    return false;
  }
}

export function markTutorialSeen(): void {
  try {
    localStorage.setItem(KEYS.tutorialSeen, 'true');
  } catch {
    // ignore
  }
}
