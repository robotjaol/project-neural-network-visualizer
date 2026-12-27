import React, { useMemo, useState } from 'react';
import { ArrowRight, Search } from 'lucide-react';
import { LAYER_LIST } from '../engine/layers';
import { ACTIVATION_LIST } from '../engine/activations';
import { LOSS_LIST } from '../engine/losses';
import { OPTIMIZER_META } from '../engine/optimizers';
import { ARCHITECTURE_PRESETS } from '../engine/sampleArchitectures';
import { Button } from '../components/ui/Button';
import type { DatasetPresetId } from '../domain/types';

interface DocsWorkspaceProps {
  onLaunchGuidedExperiment: (presetId: string, datasetId: DatasetPresetId) => void;
}

export function DocsWorkspace({ onLaunchGuidedExperiment }: DocsWorkspaceProps) {
  const [query, setQuery] = useState('');
  const q = query.trim().toLowerCase();

  const filteredLayers = useMemo(
    () =>
      LAYER_LIST.filter(
        (l) => !q || l.label.toLowerCase().includes(q) || l.description.toLowerCase().includes(q)
      ),
    [q]
  );

  const filteredActivations = useMemo(
    () =>
      ACTIVATION_LIST.filter(
        (a) => !q || a.label.toLowerCase().includes(q) || a.description.toLowerCase().includes(q)
      ),
    [q]
  );

  return (
    <main className="flex-1 overflow-y-auto p-4 lg:p-6 max-w-[1100px] w-full mx-auto space-y-8">
      <div className="flex flex-wrap items-end justify-between gap-4 border-b border-[var(--border-hairline)] pb-4">
        <div>
          <h1 className="text-xl font-semibold tracking-tight text-[var(--text-primary)]">
            Documentation & Mathematical Reference
          </h1>
          <p className="text-xs text-[var(--text-muted)] mt-1">
            Live specifications generated directly from the TensorField layer registry, optimizer kernels, and loss functions.
          </p>
        </div>
        <div className="relative w-full sm:w-64">
          <Search className="absolute left-2.5 top-2 h-3.5 w-3.5 text-[var(--text-muted)]" />
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search layers, math, activations..."
            className="w-full h-8 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] pl-8 pr-3 text-xs outline-none focus:border-[var(--accent)]"
          />
        </div>
      </div>

      {/* Guided reproducible experiments */}
      <section className="space-y-3">
        <h2 className="text-base font-semibold text-[var(--text-primary)]">
          Guided Experiments
        </h2>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
          {[
            {
              title: 'Solve Spirals with BatchNorm',
              desc: 'Deep 12 → 10 → 8 Tanh stack trained on intertwined arms with Adam.',
              preset: 'deep_spiral',
              dataset: 'spiral' as DatasetPresetId,
            },
            {
              title: 'Conv2D Spatial Feature Extraction',
              desc: 'Train a real 2D convolution + MaxPool pipeline on 6×6 stripe/cross patches.',
              preset: 'spatial_convnet',
              dataset: 'spatial_grid' as DatasetPresetId,
            },
            {
              title: 'XOR vs Linear Separability',
              desc: 'Observe why a compact MLP bends the boundary while a linear layer cannot.',
              preset: 'compact_mlp',
              dataset: 'xor' as DatasetPresetId,
            },
          ].map((g) => (
            <div
              key={g.title}
              className="interactive-card rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-4 flex flex-col justify-between gap-3"
            >
              <div>
                <h3 className="text-[13px] font-semibold text-[var(--text-primary)]">{g.title}</h3>
                <p className="text-xs text-[var(--text-muted)] mt-1 leading-relaxed">{g.desc}</p>
              </div>
              <Button
                variant="secondary"
                size="sm"
                className="self-start"
                onClick={() => onLaunchGuidedExperiment(g.preset, g.dataset)}
              >
                Load & Open <ArrowRight className="h-3.5 w-3.5" />
              </Button>
            </div>
          ))}
        </div>
      </section>

      {/* Layer catalog */}
      <section className="space-y-3">
        <h2 className="text-base font-semibold text-[var(--text-primary)]">
          Supported Layer Registry ({filteredLayers.length})
        </h2>
        <div className="overflow-x-auto rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-surface)]">
          <table className="w-full text-xs">
            <thead>
              <tr className="border-b border-[var(--border-hairline)] text-[var(--text-muted)]">
                <th className="px-4 py-2 text-left font-medium">Layer</th>
                <th className="px-4 py-2 text-left font-medium">Equation</th>
                <th className="px-4 py-2 text-left font-medium">Role</th>
              </tr>
            </thead>
            <tbody>
              {filteredLayers.map((l) => (
                <tr key={l.type} className="border-b border-[var(--border-hairline)]/50">
                  <td className="px-4 py-2.5 font-medium text-[var(--text-primary)] whitespace-nowrap">
                    {l.label}
                  </td>
                  <td className="px-4 py-2.5 font-mono text-[11px] text-[var(--accent)] whitespace-nowrap">
                    {l.mathFormula}
                  </td>
                  <td className="px-4 py-2.5 text-[var(--text-secondary)]">{l.description}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* Activations */}
      <section className="space-y-3">
        <h2 className="text-base font-semibold text-[var(--text-primary)]">
          Activation Functions
        </h2>
        <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
          {filteredActivations.map((a) => (
            <div
              key={a.id}
              className="rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-4 space-y-1.5"
            >
              <div className="flex items-baseline justify-between">
                <h3 className="text-[13px] font-semibold text-[var(--text-primary)]">{a.label}</h3>
                <span className="font-mono text-[11px] text-[var(--text-muted)]">{a.range}</span>
              </div>
              <div className="font-mono text-[11px] text-[var(--accent)]">{a.formula}</div>
              <div className="font-mono text-[11px] text-[var(--text-muted)]">{a.derivativeFormula}</div>
              <p className="text-xs text-[var(--text-secondary)] pt-1">{a.description}</p>
            </div>
          ))}
        </div>
      </section>

      {/* Optimizers & Losses */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        <section className="space-y-3">
          <h2 className="text-base font-semibold text-[var(--text-primary)]">Optimizers</h2>
          <div className="space-y-2.5">
            {Object.values(OPTIMIZER_META).map((opt) => (
              <div
                key={opt.id}
                className="rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-3.5 space-y-1"
              >
                <div className="text-[13px] font-semibold">{opt.label}</div>
                <div className="font-mono text-[11px] text-[var(--accent)]">{opt.formula}</div>
                <p className="text-xs text-[var(--text-secondary)]">{opt.description}</p>
              </div>
            ))}
          </div>
        </section>

        <section className="space-y-3">
          <h2 className="text-base font-semibold text-[var(--text-primary)]">Loss Functions</h2>
          <div className="space-y-2.5">
            {LOSS_LIST.map((loss) => (
              <div
                key={loss.id}
                className="rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-3.5 space-y-1"
              >
                <div className="text-[13px] font-semibold">{loss.label}</div>
                <div className="font-mono text-[11px] text-[var(--accent)]">{loss.formula}</div>
                <p className="text-xs text-[var(--text-secondary)]">{loss.description}</p>
              </div>
            ))}
          </div>
        </section>
      </div>

      {/* Troubleshooting */}
      <section className="rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-5 space-y-2.5 text-xs">
        <h2 className="text-sm font-semibold text-[var(--text-primary)]">
          Troubleshooting & Numerical Notes
        </h2>
        <ul className="list-disc pl-5 space-y-1.5 text-[var(--text-secondary)] leading-relaxed">
          <li>
            <strong>NaN or Infinite Gradients:</strong> Lower the learning rate (e.g. from 0.1 to 0.02), add BatchNorm between deep layers, or tighten Global Norm Gradient Clipping in Training.
          </li>
          <li>
            <strong>ReLU Finite-Difference Warnings:</strong> ReLU has a non-differentiable corner at exactly x = 0. When checking gradients on sparse binary inputs with zero-initialized biases, switch temporarily to Tanh or Leaky ReLU for machine-precision (&lt; 10⁻⁶) verification.
          </li>
          <li>
            <strong>Shape Mismatch with Conv2D:</strong> Convolutional and pooling layers require 3D spatial tensors [H, W, C] such as the 2D Pattern Grid dataset. Always insert a Flatten layer before Dense or Output.
          </li>
          <li>
            <strong>Keyboard Shortcuts:</strong> Press <kbd className="font-mono border border-[var(--border-hairline)] rounded px-1">⌘K</kbd> / <kbd className="font-mono border border-[var(--border-hairline)] rounded px-1">Ctrl+K</kbd> for the Command Palette, or <kbd className="font-mono border border-[var(--border-hairline)] rounded px-1">Space</kbd> in the Playground to start or pause training.
          </li>
        </ul>
      </section>
    </main>
  );
}
