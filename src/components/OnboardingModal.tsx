import React from 'react';
import * as Dialog from '@radix-ui/react-dialog';
import { motion } from 'framer-motion';
import { ArrowRight, Compass, X } from 'lucide-react';
import type { DatasetPresetId } from '../domain/types';
import { Button } from './ui/Button';

interface OnboardingModalProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  onStartTour: () => void;
  onLaunchPreset: (presetId: string, datasetId: DatasetPresetId) => void;
}

export function OnboardingModal({
  open,
  onOpenChange,
  onStartTour,
  onLaunchPreset,
}: OnboardingModalProps) {
  return (
    <Dialog.Root open={open} onOpenChange={onOpenChange}>
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 z-50 bg-black/35 backdrop-blur-xs" />
        <Dialog.Content asChild>
          <motion.div
            initial={{ opacity: 0, scale: 0.96, y: 10 }}
            animate={{ opacity: 1, scale: 1, y: 0 }}
            transition={{ duration: 0.22, ease: [0.22, 1, 0.36, 1] }}
            className="fixed left-1/2 top-1/2 z-50 w-[min(560px,92vw)] -translate-x-1/2 -translate-y-1/2 rounded-xl border border-[var(--border-strong)] bg-[var(--bg-surface)] p-6 shadow-2xl space-y-5"
          >
            <div className="flex items-start justify-between gap-4">
              <div className="flex items-center gap-3">
                <img
                  src="/src/assets/images/tensorfield_app_icon_1798350689662.jpg"
                  alt="TensorField"
                  className="h-10 w-10 rounded-xl object-cover shadow-xs"
                  referrerPolicy="no-referrer"
                />
                <div>
                  <Dialog.Title className="text-base font-semibold text-[var(--text-primary)]">
                    Welcome to TensorField
                  </Dialog.Title>
                  <Dialog.Description className="text-xs text-[var(--text-muted)]">
                    A modular neural network laboratory running real backpropagation in Web Workers.
                  </Dialog.Description>
                </div>
              </div>
              <Dialog.Close asChild>
                <Button variant="icon" size="icon" aria-label="Close guide">
                  <X className="h-4 w-4" />
                </Button>
              </Dialog.Close>
            </div>

            <ol className="space-y-2.5 text-xs text-[var(--text-secondary)] leading-relaxed list-decimal pl-4">
              <li>
                <strong>Train live in Playground:</strong> Press Play (or <kbd className="font-mono border border-[var(--border-hairline)] rounded px-1">Space</kbd>) to watch the decision boundary evolve and export the diagram as a high-res PNG.
              </li>
              <li>
                <strong>Hot-swap architectures:</strong> Open <strong>Architecture</strong> to add Dense, Dropout, BatchNorm, or Conv2D layers and export the full DAG diagram.
              </li>
              <li>
                <strong>Analyze & export:</strong> Inspect interactive <strong>Confusion Matrices</strong> in Weights, compare saved runs in Experiments, and export TensorFlow/Keras code.
              </li>
            </ol>

            <div className="space-y-2">
              <div className="text-[11px] font-medium text-[var(--text-muted)]">Quickstart Experiments</div>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                <button
                  type="button"
                  onClick={() => {
                    onLaunchPreset('deep_spiral', 'spiral');
                    onOpenChange(false);
                  }}
                  className="interactive-card flex items-center justify-between rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-3 text-left cursor-pointer"
                >
                  <div>
                    <div className="text-xs font-medium text-[var(--text-primary)]">Deep Spiral Net</div>
                    <div className="text-[11px] text-[var(--text-muted)]">BatchNorm + Tanh</div>
                  </div>
                  <ArrowRight className="h-3.5 w-3.5 text-[var(--text-muted)]" />
                </button>
                <button
                  type="button"
                  onClick={() => {
                    onLaunchPreset('spatial_convnet', 'spatial_grid');
                    onOpenChange(false);
                  }}
                  className="interactive-card flex items-center justify-between rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-3 text-left cursor-pointer"
                >
                  <div>
                    <div className="text-xs font-medium text-[var(--text-primary)]">2D ConvNet Demo</div>
                    <div className="text-[11px] text-[var(--text-muted)]">Conv2D + MaxPool</div>
                  </div>
                  <ArrowRight className="h-3.5 w-3.5 text-[var(--text-muted)]" />
                </button>
              </div>
            </div>

            <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
              <Button variant="tertiary" size="sm" onClick={() => onOpenChange(false)}>
                Start Experimenting
              </Button>
              <Button
                variant="primary"
                size="sm"
                onClick={() => {
                  onOpenChange(false);
                  onStartTour();
                }}
              >
                <Compass className="h-3.5 w-3.5" />
                Start Spotlight Tour (9 steps)
              </Button>
            </div>
          </motion.div>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}
