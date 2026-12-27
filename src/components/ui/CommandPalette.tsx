import { Command } from 'cmdk';
import * as Dialog from '@radix-ui/react-dialog';
import {
  Activity,
  BookOpen,
  Code2,
  Database,
  FlaskConical,
  Grid,
  Layers,
  Moon,
  Pause,
  Play,
  RotateCcw,
  Save,
  Search,
  StepForward,
  Sun,
} from 'lucide-react';
import type { DatasetPresetId, WorkspaceId } from '../../domain/types';
import { DATASET_PRESET_META } from '../../domain/config';
import { ARCHITECTURE_PRESETS } from '../../engine/sampleArchitectures';

interface CommandPaletteProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  isRunning: boolean;
  theme: 'light' | 'dark';
  onNavigate: (ws: WorkspaceId) => void;
  onToggleTrain: () => void;
  onStep: () => void;
  onReset: () => void;
  onSaveExperiment: () => void;
  onOpenExport: () => void;
  onToggleTheme: () => void;
  onSelectDataset: (id: DatasetPresetId) => void;
  onSelectPresetArch: (presetId: string) => void;
  onStartTutorial: () => void;
}

export function CommandPalette({
  open,
  onOpenChange,
  isRunning,
  theme,
  onNavigate,
  onToggleTrain,
  onStep,
  onReset,
  onSaveExperiment,
  onOpenExport,
  onToggleTheme,
  onSelectDataset,
  onSelectPresetArch,
  onStartTutorial,
}: CommandPaletteProps) {
  const run = (fn: () => void) => {
    fn();
    onOpenChange(false);
  };

  return (
    <Dialog.Root open={open} onOpenChange={onOpenChange}>
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 z-50 bg-black/30 backdrop-blur-xs" />
        <Dialog.Content
          aria-describedby={undefined}
          className="fixed left-1/2 top-[16vh] z-50 w-[min(560px,92vw)] -translate-x-1/2 overflow-hidden rounded-xl border border-[var(--border-strong)] glass-surface shadow-2xl"
        >
          <Dialog.Title className="sr-only">Command Palette</Dialog.Title>
          <Command className="flex flex-col">
            <div className="flex items-center gap-2.5 border-b border-[var(--border-hairline)] px-4 py-3">
              <Search className="h-4 w-4 text-[var(--text-muted)]" />
              <Command.Input
                placeholder="Jump to workspace, layer preset, dataset, or action..."
                className="w-full bg-transparent text-sm text-[var(--text-primary)] placeholder:text-[var(--text-muted)] outline-none"
              />
              <kbd className="font-mono text-[10px] text-[var(--text-muted)] border border-[var(--border-hairline)] rounded px-1.5 py-0.5">
                ESC
              </kbd>
            </div>
            <Command.List className="max-h-[360px] overflow-y-auto p-2 text-[13px]">
              <Command.Empty className="py-8 text-center text-xs text-[var(--text-muted)]">
                No matching command found.
              </Command.Empty>

              <Command.Group heading="Training Controls" className="px-2 py-1 text-[11px] font-medium text-[var(--text-muted)]">
                <Command.Item
                  onSelect={() => run(onToggleTrain)}
                  className="flex items-center gap-2.5 rounded-lg px-2.5 py-2 text-[var(--text-primary)] aria-selected:bg-[var(--accent-soft)] aria-selected:text-[var(--accent)] cursor-pointer"
                >
                  {isRunning ? <Pause className="h-4 w-4" /> : <Play className="h-4 w-4" />}
                  {isRunning ? 'Pause training' : 'Start training'}
                </Command.Item>
                <Command.Item
                  onSelect={() => run(onStep)}
                  className="flex items-center gap-2.5 rounded-lg px-2.5 py-2 text-[var(--text-primary)] aria-selected:bg-[var(--accent-soft)] cursor-pointer"
                >
                  <StepForward className="h-4 w-4" />
                  Step one epoch
                </Command.Item>
                <Command.Item
                  onSelect={() => run(onReset)}
                  className="flex items-center gap-2.5 rounded-lg px-2.5 py-2 text-[var(--text-primary)] aria-selected:bg-[var(--accent-soft)] cursor-pointer"
                >
                  <RotateCcw className="h-4 w-4" />
                  Reset weights & history
                </Command.Item>
                <Command.Item
                  onSelect={() => run(onSaveExperiment)}
                  className="flex items-center gap-2.5 rounded-lg px-2.5 py-2 text-[var(--text-primary)] aria-selected:bg-[var(--accent-soft)] cursor-pointer"
                >
                  <Save className="h-4 w-4" />
                  Save current experiment
                </Command.Item>
                <Command.Item
                  onSelect={() => run(onOpenExport)}
                  className="flex items-center gap-2.5 rounded-lg px-2.5 py-2 text-[var(--text-primary)] aria-selected:bg-[var(--accent-soft)] cursor-pointer"
                >
                  <Code2 className="h-4 w-4" />
                  Export Keras / JSON / CSV
                </Command.Item>
              </Command.Group>

              <Command.Group heading="Workspaces" className="mt-1 px-2 py-1 text-[11px] font-medium text-[var(--text-muted)]">
                {[
                  { id: 'playground' as WorkspaceId, label: 'Playground', icon: Activity },
                  { id: 'architecture' as WorkspaceId, label: 'Architecture Editor', icon: Layers },
                  { id: 'datasets' as WorkspaceId, label: 'Datasets', icon: Database },
                  { id: 'training' as WorkspaceId, label: 'Training Dashboard', icon: Play },
                  { id: 'weights' as WorkspaceId, label: 'Weights, Activations & Evaluation', icon: Grid },
                  { id: 'experiments' as WorkspaceId, label: 'Experiments', icon: FlaskConical },
                  { id: 'docs' as WorkspaceId, label: 'Documentation', icon: BookOpen },
                ].map((item) => (
                  <Command.Item
                    key={item.id}
                    onSelect={() => run(() => onNavigate(item.id))}
                    className="flex items-center gap-2.5 rounded-lg px-2.5 py-2 text-[var(--text-primary)] aria-selected:bg-[var(--accent-soft)] cursor-pointer"
                  >
                    <item.icon className="h-4 w-4" />
                    {item.label}
                  </Command.Item>
                ))}
              </Command.Group>

              <Command.Group heading="Datasets" className="mt-1 px-2 py-1 text-[11px] font-medium text-[var(--text-muted)]">
                {(Object.keys(DATASET_PRESET_META) as DatasetPresetId[]).map((id) => (
                  <Command.Item
                    key={id}
                    onSelect={() => run(() => onSelectDataset(id))}
                    className="flex items-center justify-between gap-2.5 rounded-lg px-2.5 py-2 text-[var(--text-primary)] aria-selected:bg-[var(--accent-soft)] cursor-pointer"
                  >
                    <span>Dataset: {DATASET_PRESET_META[id].name}</span>
                    <span className="text-[11px] text-[var(--text-muted)]">
                      {DATASET_PRESET_META[id].task}
                    </span>
                  </Command.Item>
                ))}
              </Command.Group>

              <Command.Group heading="Sample Architectures" className="mt-1 px-2 py-1 text-[11px] font-medium text-[var(--text-muted)]">
                {ARCHITECTURE_PRESETS.map((p) => (
                  <Command.Item
                    key={p.id}
                    onSelect={() => run(() => onSelectPresetArch(p.id))}
                    className="flex items-center justify-between gap-2.5 rounded-lg px-2.5 py-2 text-[var(--text-primary)] aria-selected:bg-[var(--accent-soft)] cursor-pointer"
                  >
                    <span>{p.name}</span>
                    <span className="text-[11px] text-[var(--text-muted)]">preset</span>
                  </Command.Item>
                ))}
              </Command.Group>

              <Command.Group heading="Preferences" className="mt-1 px-2 py-1 text-[11px] font-medium text-[var(--text-muted)]">
                <Command.Item
                  onSelect={() => run(onToggleTheme)}
                  className="flex items-center gap-2.5 rounded-lg px-2.5 py-2 text-[var(--text-primary)] aria-selected:bg-[var(--accent-soft)] cursor-pointer"
                >
                  {theme === 'dark' ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
                  Switch to {theme === 'dark' ? 'Light' : 'Dark'} theme
                </Command.Item>
                <Command.Item
                  onSelect={() => run(onStartTutorial)}
                  className="flex items-center gap-2.5 rounded-lg px-2.5 py-2 text-[var(--text-primary)] aria-selected:bg-[var(--accent-soft)] cursor-pointer"
                >
                  <BookOpen className="h-4 w-4" />
                  Open quickstart guide
                </Command.Item>
              </Command.Group>
            </Command.List>
          </Command>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}
