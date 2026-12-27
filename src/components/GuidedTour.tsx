import React, { useCallback, useEffect, useLayoutEffect, useState } from 'react';
import { AnimatePresence, motion } from 'framer-motion';
import { ArrowLeft, ArrowRight, Compass, X } from 'lucide-react';
import type { WorkspaceId } from '../domain/types';
import { Button } from './ui/Button';

export interface TourStep {
  id: string;
  title: string;
  workspace?: WorkspaceId;
  selector: string;
  placement?: 'top' | 'bottom' | 'left' | 'right';
  summary: string;
  actionHint: string;
  hotkey?: string;
}

export const TOUR_STEPS: TourStep[] = [
  {
    id: 'train-button',
    title: '1. Live Training Transport',
    workspace: 'playground',
    selector: '[data-tour="train-button"]',
    placement: 'bottom',
    summary:
      'Start, pause, or resume off-main-thread backpropagation running inside a dedicated Web Worker with Float64Array precision.',
    actionHint: 'Press Space anytime or click Train to watch the decision surface bend in real time.',
    hotkey: 'Space',
  },
  {
    id: 'quick-toolbar',
    title: '2. Quick Step, Reset & Presets',
    workspace: 'playground',
    selector: '[data-tour="quick-toolbar"]',
    placement: 'bottom',
    summary:
      'Advance exactly one epoch, reset weights deterministically, or switch immediately between datasets and pre-built architectures.',
    actionHint: 'Use Step (▸|) right after Reset to watch how early gradients orient hidden neurons.',
  },
  {
    id: 'playground-sidebar',
    title: '3. Model, Data & Optimizer Controls',
    workspace: 'playground',
    selector: '[data-tour="playground-sidebar"]',
    placement: 'right',
    summary:
      'Toggle between Model, Data, Train, and Diagnostics tabs to add/remove hidden layers, pick feature transforms (x₁², x₁x₂, sin), and tune Adam, Momentum, RMSProp, or SGD.',
    actionHint: 'Try switching to Data and enabling x₁² + x₂² on Concentric Circles for instant linear separability.',
  },
  {
    id: 'decision-surface',
    title: '4. Decision Surface & Contour Probe',
    workspace: 'playground',
    selector: '[data-tour="decision-surface"]',
    placement: 'right',
    summary:
      'Live DPR-scaled canvas displaying the learned probability field with a smooth marching-squares p = 0.5 boundary contour across Train, Validation, and Test splits.',
    actionHint: 'Hover anywhere over the plot to read exact (x₁, x₂) coordinates and predicted probabilities.',
  },
  {
    id: 'computational-graph',
    title: '5. Interactive Topology & PNG Export',
    workspace: 'playground',
    selector: '[data-tour="computational-graph"]',
    placement: 'left',
    summary:
      'Weighted connections use cobalt (positive) and amber (negative) scaled by magnitude. Click any neuron or edge to inspect live activations, biases, and gradients — or export as crisp 3× PNG.',
    actionHint: 'Click the PNG button above the diagram to download a high-resolution image matching your active theme.',
  },
  {
    id: 'inspector-panel',
    title: '6. Contextual Inspector Panel',
    workspace: 'playground',
    selector: '[data-tour="inspector-panel"]',
    placement: 'left',
    summary:
      'Displays exact input/output tensor shapes, weight mean/std, gradient norms, zero-activation ratio, and live run status for whichever layer, neuron, or connection is selected.',
    actionHint: 'Select a connection in the graph to inspect its exact ∂L/∂w gradient magnitude.',
  },
  {
    id: 'architecture-editor',
    title: '7. Hot-Swappable Architecture Editor',
    workspace: 'architecture',
    selector: '[data-tour="arch-toolbar"]',
    placement: 'bottom',
    summary:
      'Drag, reorder, duplicate, and connect all 10 plugin layer types (Dense, Conv2D, MaxPool2D, AvgPool2D, BatchNorm, Dropout, Flatten) with live Kahn DAG validation and weight preservation.',
    actionHint: 'Click Export PNG here to export the full Architecture DAG diagram with tensor shapes and parameter counts.',
  },
  {
    id: 'weights-confusion',
    title: '8. Weights, Gradients & Confusion Matrix',
    workspace: 'weights',
    selector: '[data-tour="weights-tabs"]',
    placement: 'bottom',
    summary:
      'Inspect parameter/gradient histograms, weight heatmaps, per-sample predictions, and switch to Confusion Matrix & Eval to toggle Counts / Row % / All % and pinpoint top misclassified class pairs.',
    actionHint: 'Click any cell in the Confusion Matrix to highlight its row/column shares and error attribution.',
  },
  {
    id: 'export-and-palette',
    title: '9. Export Code, Diagrams & Command Palette',
    workspace: 'playground',
    selector: '[data-tour="export-actions"]',
    placement: 'bottom',
    summary:
      'Save runs for side-by-side experiment diffs, export runnable TensorFlow/Keras Python code, high-DPI PNG diagrams (2×/3×/4×), JSON configs, or CSV datasets.',
    actionHint: 'Press ⌘K (or Ctrl+K) anytime to jump between workspaces, datasets, themes, or relaunch this tour.',
    hotkey: '⌘K',
  },
];

interface GuidedTourProps {
  active: boolean;
  stepIndex: number;
  currentWorkspace: WorkspaceId;
  onStepChange: (index: number) => void;
  onNavigateWorkspace: (workspace: WorkspaceId) => void;
  onClose: () => void;
}

interface Rect {
  top: number;
  left: number;
  width: number;
  height: number;
}

export function GuidedTour({
  active,
  stepIndex,
  currentWorkspace,
  onStepChange,
  onNavigateWorkspace,
  onClose,
}: GuidedTourProps) {
  const step = TOUR_STEPS[Math.max(0, Math.min(TOUR_STEPS.length - 1, stepIndex))];
  const [rect, setRect] = useState<Rect | null>(null);
  const [viewport, setViewport] = useState({ w: 1440, h: 900 });

  const measureTarget = useCallback(() => {
    setViewport({ w: window.innerWidth, h: window.innerHeight });
    const el = document.querySelector(step.selector) as HTMLElement | null;
    if (!el) {
      setRect(null);
      return;
    }
    const r = el.getBoundingClientRect();
    if (r.width === 0 || r.height === 0) {
      setRect(null);
      return;
    }
    const pad = 6;
    setRect({
      top: Math.max(4, r.top - pad),
      left: Math.max(4, r.left - pad),
      width: Math.min(window.innerWidth - 8, r.width + pad * 2),
      height: Math.min(window.innerHeight - 8, r.height + pad * 2),
    });
  }, [step.selector]);

  // Navigate to the step's workspace if needed, then measure after transition settles
  useEffect(() => {
    if (!active) return;
    if (step.workspace && step.workspace !== currentWorkspace) {
      onNavigateWorkspace(step.workspace);
    }
    const t1 = window.setTimeout(measureTarget, 80);
    const t2 = window.setTimeout(measureTarget, 320);
    const t3 = window.setTimeout(measureTarget, 560);
    return () => {
      window.clearTimeout(t1);
      window.clearTimeout(t2);
      window.clearTimeout(t3);
    };
  }, [active, step, currentWorkspace, onNavigateWorkspace, measureTarget]);

  // Re-measure on resize or scroll
  useLayoutEffect(() => {
    if (!active) return;
    window.addEventListener('resize', measureTarget);
    window.addEventListener('scroll', measureTarget, true);
    return () => {
      window.removeEventListener('resize', measureTarget);
      window.removeEventListener('scroll', measureTarget, true);
    };
  }, [active, measureTarget]);

  // Keyboard navigation
  useEffect(() => {
    if (!active) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        onClose();
      } else if (e.key === 'ArrowRight' || e.key === 'Enter') {
        e.preventDefault();
        if (stepIndex >= TOUR_STEPS.length - 1) onClose();
        else onStepChange(stepIndex + 1);
      } else if (e.key === 'ArrowLeft') {
        e.preventDefault();
        if (stepIndex > 0) onStepChange(stepIndex - 1);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [active, stepIndex, onStepChange, onClose]);

  // Compute safe popover position that never overlaps the highlighted target or viewport edges
  const cardW = Math.min(352, viewport.w - 28);
  const estCardH = 224;
  const margin = 16;

  let cardTop = Math.round((viewport.h - estCardH) / 2);
  let cardLeft = Math.round((viewport.w - cardW) / 2);

  if (rect) {
    const preferred = step.placement ?? 'bottom';
    const spaceBelow = viewport.h - (rect.top + rect.height);
    const spaceAbove = rect.top;
    const spaceRight = viewport.w - (rect.left + rect.width);
    const spaceLeft = rect.left;

    const place = (p: 'top' | 'bottom' | 'left' | 'right') => {
      if (p === 'bottom' && spaceBelow >= estCardH + margin) {
        return {
          top: rect.top + rect.height + 14,
          left: rect.left + rect.width / 2 - cardW / 2,
        };
      }
      if (p === 'top' && spaceAbove >= estCardH + margin) {
        return {
          top: rect.top - estCardH - 14,
          left: rect.left + rect.width / 2 - cardW / 2,
        };
      }
      if (p === 'right' && spaceRight >= cardW + margin) {
        return {
          top: rect.top + Math.min(24, rect.height / 2 - 40),
          left: rect.left + rect.width + 14,
        };
      }
      if (p === 'left' && spaceLeft >= cardW + margin) {
        return {
          top: rect.top + Math.min(24, rect.height / 2 - 40),
          left: rect.left - cardW - 14,
        };
      }
      return null;
    };

    const chosen =
      place(preferred) ??
      place('bottom') ??
      place('right') ??
      place('left') ??
      place('top') ?? {
        top: viewport.h - estCardH - 20,
        left: viewport.w / 2 - cardW / 2,
      };

    cardTop = Math.max(14, Math.min(viewport.h - estCardH - 14, chosen.top));
    cardLeft = Math.max(14, Math.min(viewport.w - cardW - 14, chosen.left));
  }

  return (
    <AnimatePresence>
      {active && (
        <div
          className="fixed inset-0 z-[70] pointer-events-auto"
          role="dialog"
          aria-modal="true"
          aria-label={`Guided tour step ${stepIndex + 1} of ${TOUR_STEPS.length}: ${step.title}`}
        >
          {/* SVG Spotlight Mask Backdrop */}
          <svg
            className="fixed inset-0 h-full w-full pointer-events-auto"
            onClick={onClose}
            aria-hidden="true"
          >
            <defs>
              <mask id="tf-tour-spotlight-mask">
                <rect x="0" y="0" width="100%" height="100%" fill="white" />
                {rect && (
                  <motion.rect
                    initial={false}
                    animate={{
                      x: rect.left,
                      y: rect.top,
                      width: rect.width,
                      height: rect.height,
                    }}
                    transition={{ type: 'spring', stiffness: 360, damping: 32 }}
                    rx="12"
                    fill="black"
                  />
                )}
              </mask>
            </defs>
            <rect
              x="0"
              y="0"
              width="100%"
              height="100%"
              fill="rgba(2, 6, 23, 0.56)"
              mask="url(#tf-tour-spotlight-mask)"
            />
          </svg>

          {/* Animated Highlight Ring around active target */}
          {rect && (
            <motion.div
              initial={false}
              animate={{
                top: rect.top,
                left: rect.left,
                width: rect.width,
                height: rect.height,
              }}
              transition={{ type: 'spring', stiffness: 360, damping: 32 }}
              className="fixed pointer-events-none rounded-xl border-2 border-[var(--accent)] shadow-[0_0_0_4px_rgba(37,99,235,0.25),0_0_28px_rgba(37,99,235,0.35)]"
            />
          )}

          {/* Floating Guided Tour Card */}
          <motion.div
            key={step.id}
            initial={{ opacity: 0, y: 10, scale: 0.97 }}
            animate={{ opacity: 1, y: 0, scale: 1, top: cardTop, left: cardLeft }}
            exit={{ opacity: 0, scale: 0.97 }}
            transition={{ type: 'spring', stiffness: 380, damping: 32 }}
            style={{ width: cardW }}
            className="fixed z-[72] rounded-xl border border-[var(--border-strong)] bg-[var(--bg-surface)] p-4 shadow-2xl space-y-3"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-start justify-between gap-3">
              <div className="space-y-0.5 min-w-0">
                <div className="flex items-center gap-1.5 text-[11px] font-medium text-[var(--accent)]">
                  <Compass className="h-3.5 w-3.5 shrink-0" />
                  <span>
                    Guided Tour · {stepIndex + 1} / {TOUR_STEPS.length}
                  </span>
                </div>
                <h3 className="text-[14px] font-semibold text-[var(--text-primary)] leading-snug">
                  {step.title}
                </h3>
              </div>
              <Button
                variant="icon"
                size="icon"
                className="h-7 w-7 shrink-0"
                onClick={onClose}
                aria-label="Exit guided tour"
              >
                <X className="h-3.5 w-3.5" />
              </Button>
            </div>

            <p className="text-xs leading-relaxed text-[var(--text-secondary)]">
              {step.summary}
            </p>

            <div className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-subtle)]/75 px-3 py-2 text-[11.5px] leading-snug text-[var(--text-primary)] flex items-start justify-between gap-2">
              <span>
                <strong className="font-semibold text-[var(--accent)]">Try this:</strong>{' '}
                {step.actionHint}
              </span>
              {step.hotkey && (
                <kbd className="shrink-0 rounded border border-[var(--border-strong)] bg-[var(--bg-surface)] px-1.5 py-0.5 font-mono text-[10px] text-[var(--text-secondary)]">
                  {step.hotkey}
                </kbd>
              )}
            </div>

            {/* Progress dots + navigation */}
            <div className="flex items-center justify-between gap-2 pt-1">
              <div className="flex items-center gap-1" aria-hidden="true">
                {TOUR_STEPS.map((s, idx) => (
                  <button
                    key={s.id}
                    type="button"
                    onClick={() => onStepChange(idx)}
                    aria-label={`Jump to step ${idx + 1}: ${s.title}`}
                    className={`h-1.5 rounded-full transition-all duration-200 cursor-pointer ${
                      idx === stepIndex
                        ? 'w-5 bg-[var(--accent)]'
                        : idx < stepIndex
                          ? 'w-1.5 bg-[var(--accent)]/50'
                          : 'w-1.5 bg-[var(--border-strong)]'
                    }`}
                  />
                ))}
              </div>

              <div className="flex items-center gap-1.5">
                {stepIndex > 0 && (
                  <Button
                    variant="secondary"
                    size="sm"
                    onClick={() => onStepChange(stepIndex - 1)}
                  >
                    <ArrowLeft className="h-3 w-3" />
                    Back
                  </Button>
                )}
                <Button
                  variant="primary"
                  size="sm"
                  onClick={() => {
                    if (stepIndex >= TOUR_STEPS.length - 1) onClose();
                    else onStepChange(stepIndex + 1);
                  }}
                >
                  {stepIndex >= TOUR_STEPS.length - 1 ? 'Finish' : 'Next'}
                  {stepIndex < TOUR_STEPS.length - 1 && <ArrowRight className="h-3 w-3" />}
                </Button>
              </div>
            </div>
          </motion.div>
        </div>
      )}
    </AnimatePresence>
  );
}
