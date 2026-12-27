<div align="center">
  <img src="docs/assets/app-icon.jpg" alt="TensorField app icon" width="88" height="88" />
  <h1>TensorField</h1>
  <p><strong>Modular neural network laboratory for visual architecture design, real-time backpropagation training, interactive error analysis, high-resolution diagram export, and reproducible experiment management.</strong></p>

  <p>
    <img alt="React 19" src="https://img.shields.io/badge/React-19-2563EB?style=flat-square&logo=react&logoColor=white" />
    <img alt="TypeScript" src="https://img.shields.io/badge/TypeScript-7.0-3178C6?style=flat-square&logo=typescript&logoColor=white" />
    <img alt="Vite 8" src="https://img.shields.io/badge/Vite-8.3-646CFF?style=flat-square&logo=vite&logoColor=white" />
    <img alt="Tailwind CSS v4" src="https://img.shields.io/badge/Tailwind_CSS-v4-06B6D4?style=flat-square&logo=tailwindcss&logoColor=white" />
    <img alt="Framer Motion" src="https://img.shields.io/badge/Motion-Spring_+_Skeleton_Loaders-059669?style=flat-square" />
    <img alt="Web Worker Engine" src="https://img.shields.io/badge/Engine-Float64Array_+_Web_Worker-0F172A?style=flat-square" />
  </p>

  <p>
    <a href="#whats-new-in-the-latest-uiux">What's New</a> ·
    <a href="#screenshots">Screenshots</a> ·
    <a href="#key-features">Features</a> ·
    <a href="#architecture">Architecture</a> ·
    <a href="#mathematical-engine">Math Engine</a> ·
    <a href="#getting-started">Getting Started</a>
  </p>
</div>

<p align="center">
  <img src="docs/screenshots/playground.png" alt="TensorField Playground workspace with live neural network training, smooth marching-squares contour, Tour launcher, and one-click PNG export" width="100%" />
</p>

---

## What's New in the Latest UI/UX

- **Continuous (`∞`), Timed & Epoch-Budgeted Simulation Modes**: Train freely without limits in **`Continuous ∞`** mode (streaming live inside the Web Worker with an indeterminate progress bar and `ep/s` throughput until paused or stopped), cap by a **fixed epoch target**, or run against an exact **wall-clock `Time Limit` budget** (`3s–120s`) with live countdown timer — controllable from both **Training** and **Playground → Train**.
- **Smart Duration & Epoch Estimator + Playback Pace**: `estimateTrainingSchedule` analyzes dataset difficulty, sample count, noise, parameter count, FLOPs, and `Conv2D` overhead in real time to recommend epochs, wall-clock budget, batch size, and ms/epoch pace with one-click **`Apply Estimate` / `Use Est.`**. Dial in an optional **Playback Pace** (`0–120 ms/ep`) to watch decision boundaries evolve smoothly in real time.
- **5 Curated Project Templates**: Launch pre-calibrated architectures, synthetic datasets, and run schedules in one click — **Continuous Spiral Sandbox**, **Timed XOR Benchmark (`10s`)**, **Fast Radial Classifier**, **2D ConvNet Pattern Lab**, and **Nonlinear Surface Fit**.
- **“Welcome Neural People” Entry Loading Screen**: Animated startup splash with TensorField’s breathing app-icon halo, neural lattice lines, and a progress bar synced to Web Worker engine readiness (click anywhere to skip).
- **Spotlight Interactive Guided Tour (9 Steps)**: Launches from the **Tour** toolbar button, Quickstart modal, or `⌘K` palette. Features an animated SVG spotlight cutout, pulsing focus ring, smart viewport-safe card placement, keyboard navigation (`←` / `→` / `Esc`), and automatic workspace switching across **Playground → Architecture → Weights & Confusion Matrix**.
- **High-Resolution PNG Diagram Export (`2×` / `3×` / `4×`)**: Export either the **Neural Network Topology** or the full **Computational Graph DAG** as crisp rasterized PNGs directly from **Playground**, **Architecture**, or the **Export** modal — automatically matching your active light or dark theme.
- **Interactive Confusion Matrix & Error Analysis**: Dedicated matrix heatmap inside **Weights → Confusion Matrix & Eval** with **`Counts` / `Row %` / `All %`** modes, row & column marginals, hover/click cell attribution, automatic **Misclassification Breakdown** cards, and animated per-class F1-Score bars.
- **Fluid Motion System & Skeleton Loaders**: Spring-eased hover/press micro-interactions on cards, buttons, sliders, switches, navbar items, graph nodes, and table rows; `AnimatePresence` workspace transitions; shimmer **skeleton loaders**; and an ultra-thin indeterminate top progress bar (all respecting `prefers-reduced-motion`).

---

## Overview

Most browser-based neural network demos are static visual toys with hard-coded two-layer MLPs and opaque math. **TensorField** is built as a modular, extensible client-side machine learning laboratory that separates the interactive workbench from a pure TypeScript computational engine. Every loss value, gradient norm, decision-boundary contour, confusion matrix cell, PNG diagram, and exported TensorFlow/Keras script comes directly from live typed-array forward and backward passes running off the main thread in a Web Worker.

---

## Screenshots

### Entry Loading Screen — “Welcome Neural People”
Animated startup splash synced to Web Worker engine initialization with a breathing app-icon halo and click-to-skip support.

<img src="docs/screenshots/welcome.png" alt="TensorField Welcome Neural People animated entry loading screen" width="100%" />

### Playground — Light & Dark Themes
Live training on Concentric Circles (97.6% validation accuracy at epoch 160) featuring a smooth marching-squares contour, interactive computational graph with one-click **`PNG`** export, **`Tour`** launcher, live curves, layer inspector, and epoch replay scrubber.

| Light Mode | Dark Mode |
| --- | --- |
| <img src="docs/screenshots/playground.png" alt="TensorField Playground in light mode with PNG export and Tour controls" /> | <img src="docs/screenshots/playground-dark.png" alt="TensorField Playground in dark mode" /> |

### Interactive Spotlight Guided Tour
Step-by-step live highlighting with smooth spring morphing, actionable **"Try this"** tips, hotkey badges, progress dots, and automatic cross-workspace navigation.

| Step 4 · Decision Surface Spotlight | Step 7 · Architecture Editor Spotlight |
| --- | --- |
| <img src="docs/screenshots/tour-decision.png" alt="TensorField Guided Tour spotlighting the Decision Surface" /> | <img src="docs/screenshots/tour-arch.png" alt="TensorField Guided Tour auto-navigated to Architecture Editor toolbar" /> |

### High-Resolution Diagram Export (`2×` / `3×` / `4×` PNG)
Live preview and instant rasterized PNG export from the **Export** modal (as well as one-click `3×` export buttons in Playground and Architecture).

| Network Topology PNG (`2460 × 1290 px`) | Architecture DAG PNG (`3030 × 858 px`) |
| --- | --- |
| <img src="docs/screenshots/export-png-topology.png" alt="Export modal showing Network Topology PNG preview" /> | <img src="docs/screenshots/export-png-dag.png" alt="Export modal showing Computational Graph DAG PNG preview" /> |

### Interactive Confusion Matrix & Per-Class Error Analysis
Switch between `Counts`, `Row %`, and `All %`, inspect row/column totals, click any cell or error pair to isolate misclassification attribution, and read animated F1-Score bars alongside train-vs-validation fit diagnosis.

| Confusion Matrix (`Row %` & Active Error Attribution) | Weights, Gradients & Matrix Shortcut |
| --- | --- |
| <img src="docs/screenshots/evaluation.png" alt="TensorField interactive Confusion Matrix showing Row percentages, highlighted error cell, misclassification breakdown, and animated F1 bars" /> | <img src="docs/screenshots/weights.png" alt="TensorField Weights workspace with quick Confusion Matrix shortcut banner, histograms, and weight heatmaps" /> |

### Hot-Swappable Architecture Editor
Add, reorder, duplicate, connect, and configure all 10 layer types with live Kahn DAG validation, shape inference, weight-preservation impact checks, and one-click **`Export PNG`**.

<img src="docs/screenshots/architecture.png" alt="TensorField Architecture Editor with layer library, DAG graph canvas, Export PNG button, and configuration inspector" width="100%" />

### Continuous, Timed & Budgeted Simulation Planner
Configure **`Epochs`**, **`Continuous ∞`**, or **`Time Limit`** schedules with live duration estimation, one-click **`Apply Estimate`**, optional **`Playback Pace`**, and 5 curated **Project Templates** directly in **Training** or inside **Playground → Train**.

| Training Dashboard · Schedule, Estimator & Project Templates | Playground → Train · Timed XOR Run (`100.0%` Val Acc) |
| --- | --- |
| <img src="docs/screenshots/training.png" alt="TensorField Training Dashboard showing Simulation Schedule, Recommended Budget estimator, and 5 Project Templates" /> | <img src="docs/screenshots/playground-runmode.png" alt="TensorField Playground Train tab showing Run Mode selector, 10s Time Limit, compact Est. card, and 100 percent XOR decision boundary" /> |

| Continuous `∞` Mode Live (Spiral Sandbox · `21 ep/s`) | Timed Mode Live (`10s` Budget Countdown · `97.6%` Val Acc) |
| --- | --- |
| <img src="docs/screenshots/continuous-mode.png" alt="TensorField Continuous Spiral Sandbox streaming past epoch 59 over infinity at 21 epochs per second with live loss and accuracy curves" /> | <img src="docs/screenshots/timed-mode.png" alt="TensorField Timed XOR Benchmark counting down from 10s budget with 7.8s remaining at epoch 224" /> |

### Datasets Workspace
<img src="docs/screenshots/datasets.png" alt="TensorField Datasets workspace with generator controls, scatter plot, and feature histograms" width="100%" />

### Experiments Comparison & TensorFlow/Keras Export

| Experiment Comparison & Config Diff | Python TensorFlow/Keras Export |
| --- | --- |
| <img src="docs/screenshots/experiments.png" alt="TensorField Experiments workspace comparing two runs side by side with configuration diffs" /> | <img src="docs/screenshots/export-keras.png" alt="TensorField Export modal showing generated TensorFlow Keras Python code" /> |

### Searchable Math Docs & Mobile Layout

| Registry-Driven Math Documentation | Mobile Workbench (`390×844`) |
| --- | --- |
| <img src="docs/screenshots/docs.png" alt="TensorField Docs workspace showing guided experiments and supported layer equations" /> | <img src="docs/screenshots/mobile.png" alt="TensorField mobile layout at 390 by 844 pixels" width="280" /> |

---

## Key Features

- **Real Neural Execution Engine (`Float64Array`)**: Forward propagation, loss computation, analytical backpropagation, mini-batch training, L1/L2 regularization, inverted dropout, batch normalization, global norm gradient clipping, and NaN/Inf safety guards.
- **Registry-Based Layer Plugins (10 Layer Types)**: `Input`, `Dense`, `Activation`, `Dropout`, `BatchNorm`, `Conv2D`, `MaxPool2D`, `AvgPool2D`, `Flatten`, and `Output`.
- **Optimizers, Losses & Scheduling**:
  - Optimizers: `SGD`, `Momentum`, `RMSProp`, `Adam`
  - Activations: `ReLU`, `Leaky ReLU`, `Sigmoid`, `Tanh`, `Softmax`, `Linear`
  - Losses: `MSE`, `Binary Cross-Entropy`, `Categorical Cross-Entropy`
  - LR Schedules: `Constant`, `Step Decay`, `Exponential Decay`, `Cosine Annealing`
  - Early stopping with configurable patience and minimum delta
- **Datasets Subsystem**: 8 reproducible seeded datasets (`Spirals`, `Concentric Circles`, `XOR Quadrants`, `Gaussian Clusters` 2–4 classes, `Half Moons`, `Linearly Separable`, `Nonlinear Surface` regression, and `2D Pattern Grid` 6×6 patches for `Conv2D`), feature transforms (`x₁`, `x₂`, `x₁²`, `x₂²`, `x₁x₂`, `sin(x₁)`, `sin(x₂)`), normalization (`None`, `Z-score`, `Min-Max`), configurable train/val/test splits, and CSV import/export.
- **Off-Main-Thread Training & Diagnostics**: Web Worker execution supporting **`Epochs`**, **`Continuous ∞`**, and **`Time Limit`** (`3s–120s`) run modes, live `ep/s` throughput, wall-clock countdown, optional **`Playback Pace`** (`0–120 ms/ep`), smart duration/epoch estimator (`estimateTrainingSchedule`), 5 **Project Templates**, play/pause/resume, single-epoch stepping, deterministic seed replay, checkpointing, epoch history scrubber, and central finite-difference gradient checking.
- **Reproducible Experiments & Multi-Format Export**: Save runs in `localStorage`, compare 2–4 runs with overlaid curves and configuration diffs, import/export JSON, and export Python **TensorFlow/Keras**, **Diagram PNG (`2×`/`3×`/`4×`)**, JSON config, metrics CSV, and dataset CSV.
- **Keyboard-First UX**: `Space` to train/pause, `⌘K` / `Ctrl+K` command palette, `←`/`→`/`Esc` inside the Spotlight Guided Tour, light/dark themes, smooth hover transitions, skeleton loaders, and responsive layout tested down to `390×844`.

---

## Architecture

```text
src/
├── domain/          # Strict TypeScript models (types.ts) and centralized limits/presets (config.ts)
├── engine/          # Pure TS neural engine (zero React imports, Float64Array kernels)
│   ├── prng.ts      # Seeded Mulberry32 PRNG, Box-Muller normals, Fisher-Yates shuffle
│   ├── tensor.ts    # Shapes, Xavier/He/Normal/Uniform/Zeros initializers, finiteness checks
│   ├── activations.ts
│   ├── losses.ts
│   ├── optimizers.ts
│   ├── layers.ts    # Registry-based plugin definitions for all 10 layer types
│   ├── graph.ts     # DAG sorting (Kahn), cycle detection, shape inference, hot-swap analyzer
│   ├── model.ts     # NeuralNetwork class: trainEpoch, evaluateSplit, applyHotSwap, serialize
│   ├── gradientCheck.ts
│   ├── evaluation.ts
│   ├── exporter.ts  # Keras (.py), Config (.json), Metrics (.csv), Dataset (.csv)
│   ├── trainingPlanner.ts # Pure duration/epoch estimator & 5 Project Templates
│   ├── sampleArchitectures.ts
│   └── engine.test.ts
├── datasets/        # Synthetic generators (incl. 6×6 spatial_grid), transforms, splits, CSV parser
├── training/        # Dedicated Web Worker (Epochs / Continuous ∞ / Timed + pacing) and hook bridge
├── services/        # Versioned localStorage persistence and experiment diff utilities
├── visualizations/  # DPR decision boundary, SVG network diagram, PNG exporter, ConfusionMatrix, charts, heatmaps
│   ├── exportDiagramPng.ts  # High-DPI SVG-to-PNG rasterizer (Topology & Architecture DAG)
│   ├── ConfusionMatrix.tsx  # Interactive matrix (Counts/Row%/All%, marginals, cell attribution, error pairs)
│   ├── DecisionBoundaryCanvas.tsx
│   ├── NetworkDiagram.tsx
│   ├── MetricsChart.tsx
│   ├── HeatmapMatrix.tsx
│   └── SpatialFilterView.tsx
├── components/      # Shared UI primitives, WelcomeScreen, GuidedTour, ExportModal, OnboardingModal, CommandPalette, Skeleton
│   ├── WelcomeScreen.tsx    # "Welcome Neural People" animated entry splash synced to worker boot
│   ├── GuidedTour.tsx       # 9-step SVG spotlight guided tour with cross-workspace navigation
│   └── ui/Skeleton.tsx      # Shimmer Skeleton, WorkspaceSkeleton, LoadingSpinner, TopLoadingBar
└── workspaces/      # Playground, Architecture, Datasets, Training, Weights, Experiments, Docs
```

```text
┌───────────────────┐     postMessage     ┌─────────────────────────┐
│  React Workbench  │ ◄─────────────────► │  training.worker.ts     │
│  Motion · Tour    │                     │  (NeuralNetwork Engine) │
└─────────┬─────────┘                     └────────────┬────────────┘
          │                                            │
          ▼                                            ▼
┌───────────────────┐                     ┌─────────────────────────┐
│ localStorage      │                     │ Float64Array Kernels    │
│ PNG / Keras / CSV │                     │ layers · losses · optim │
└───────────────────┘                     └─────────────────────────┘
```

### Supported Layer Registry

| Layer | Input Shape | Output Shape | Key Role |
| --- | --- | --- | --- |
| `input` | Configured | `[D]` or `[H, W, C]` | Entry tensor definition |
| `dense` | `[in]` | `[units]` | Fully connected affine projection + optional activation |
| `activation` | Any | Same as input | Standalone elementwise or vector nonlinearity |
| `dropout` | Any | Same as input | Inverted dropout during training |
| `batchnorm` | Any | Same as input | Mini-batch normalization with learnable `γ`, `β` |
| `conv2d` | `[H, W, C]` | `[H', W', F]` | 2D spatial convolution with learnable filters |
| `maxpool2d` | `[H, W, C]` | `[H', W', C]` | Maximum-value spatial downsampling |
| `avgpool2d` | `[H, W, C]` | `[H', W', C]` | Average-value spatial downsampling |
| `flatten` | `[H, W, C]` | `[H·W·C]` | Reshapes spatial feature maps to 1D vector |
| `output` | `[in]` | `[outputs]` | Task-aligned prediction head (`sigmoid`/`softmax`/`linear`) |

---

## Mathematical Engine

- **Analytical Forward & Backward Passes**: All dense, convolutional, pooling, dropout, and batch-normalization layers run batch-aware `Float64Array` kernels. `Softmax` applies its full Jacobian-vector product when paired with general losses, and cross-entropy guards logarithms against numerical underflow.
- **Optimizers**: `SGD`, `Momentum`, `RMSProp`, and bias-corrected `Adam` with L1/L2 weight decay and configurable global gradient-norm clipping.
- **Gradient Verification**: Central finite differences compute $\frac{\mathcal{L}(\theta + \epsilon) - \mathcal{L}(\theta - \epsilon)}{2\epsilon}$ ($\epsilon = 10^{-5}$, tolerance `1e-4`). Smooth activations (`tanh`/`sigmoid`) verify to `< 1e-6` relative error across both dense and `Conv2D + AvgPool2D + Flatten` pipelines.

---

## Tech Stack

- **Frontend**: React 19, TypeScript 7, Tailwind CSS v4, Framer Motion
- **UI Primitives & Feedback**: Radix UI (`dialog`, `popover`, `tooltip`, `slider`, `switch`, `collapsible`), `cmdk`, `sonner`, `lucide-react`
- **Tooling**: Vite 8, `tsx` (Node.js test runner)
- **Persistence**: Client-side `localStorage` (schema version `2`) — zero backend or API keys required.

---

## Getting Started

### Requirements
- **Node.js** 20+ (tested on Node.js 22)
- **npm** 10+

### Commands

```bash
npm install
npm run dev
```

Open `http://localhost:3000`.

| Script | Description |
| --- | --- |
| `npm run dev` | Start Vite dev server on port `3000` |
| `npm run build` | Build production bundle to `dist/` |
| `npm run preview` | Preview production build locally |
| `npm run lint` | Run TypeScript type checking (`tsc --noEmit`) |
| `npx tsx --test src/engine/engine.test.ts` | Run the pure-engine unit & integration test suite (`14/14` tests) |

---

## Performance Limits & Scope

Centralized limits live in `src/domain/config.ts` (`PERFORMANCE_LIMITS`):

- Max samples: `1,200` (min `40`) · Max layers: `16` · Max dense units: `64` · Max `Conv2D` filters: `16`
- Fixed-epoch target slider: `20–800` (max `1,000`) · Timed budget: `3s–120s` · `Continuous ∞`: unlimited until paused/stopped or early stopped
- Playback pace delay: `0–120 ms/ep` · 2D decision-boundary grid: `48 × 48`
- Max epoch replay frames: `120` · Max saved experiments in `localStorage`: `40`

### Current Limitations
- Compute executes on CPU typed arrays inside a Web Worker; WebGPU compute kernels are not yet implemented.
- Graphs are validated as DAGs and executed sequentially in topological order (multi-branch residual skip concatenation is on the roadmap).

---

## Roadmap

- Multi-branch computational graphs (residual skip connections and concatenation layers)
- Optional WebGPU acceleration backend with automatic CPU fallback
- Additional built-in regression and multiclass spatial datasets
- Layer-by-layer activation playback across saved replay frames

---

<div align="center">
  <img src="docs/assets/og-preview.jpg" alt="TensorField laboratory preview card" width="720" />
</div>
