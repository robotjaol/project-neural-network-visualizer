import type {
  ComputationalGraph,
  DatasetPresetId,
  LayerNode,
  TaskType,
} from '../domain/types';
import { SCHEMA_VERSION } from '../domain/config';
import { buildSequentialEdges } from './graph';

export interface ArchitecturePreset {
  id: string;
  name: string;
  description: string;
  recommendedDataset: DatasetPresetId;
  recommendedLR: number;
  build: (inputShape: number[], outputDim: number, task: TaskType) => ComputationalGraph;
}

function makeNode(
  id: string,
  name: string,
  type: LayerNode['type'],
  params: LayerNode['params'],
  idx: number
): LayerNode {
  return {
    id,
    name,
    type,
    params,
    position: { x: 36 + idx * 202, y: 140 },
  };
}

export function createGraphFromNodes(
  id: string,
  name: string,
  description: string,
  nodes: LayerNode[],
  task: TaskType
): ComputationalGraph {
  const now = new Date().toISOString();
  return {
    id,
    name,
    description,
    schemaVersion: SCHEMA_VERSION,
    nodes,
    edges: buildSequentialEdges(nodes),
    task,
    createdAt: now,
    updatedAt: now,
  };
}

export const ARCHITECTURE_PRESETS: ArchitecturePreset[] = [
  {
    id: 'compact_mlp',
    name: 'Compact MLP (6 → 4)',
    description: 'Smooth Tanh hidden layers ideal for circles, moons, and XOR.',
    recommendedDataset: 'circle',
    recommendedLR: 0.03,
    build: (inputShape, outputDim, task) =>
      createGraphFromNodes(
        'arch_compact_mlp',
        'Compact MLP',
        'Two-layer Tanh classifier with clean decision contours.',
        [
          makeNode('layer_in', 'Input', 'input', { inputShape: [...inputShape] }, 0),
          makeNode('layer_d1', 'Hidden 1', 'dense', { units: 6, activation: 'tanh', initializer: 'xavier', useBias: true }, 1),
          makeNode('layer_d2', 'Hidden 2', 'dense', { units: 4, activation: 'tanh', initializer: 'xavier', useBias: true }, 2),
          makeNode(
            'layer_out',
            'Output',
            'output',
            {
              units: outputDim,
              activation: task === 'regression' ? 'linear' : task === 'multiclass' ? 'softmax' : 'sigmoid',
              initializer: 'xavier',
              useBias: true,
            },
            3
          ),
        ],
        task
      ),
  },
  {
    id: 'deep_spiral',
    name: 'Deep Spiral Net (12 → 10 → 8)',
    description: 'Higher-capacity network with BatchNorm for complex intertwined spirals.',
    recommendedDataset: 'spiral',
    recommendedLR: 0.025,
    build: (inputShape, outputDim, task) =>
      createGraphFromNodes(
        'arch_deep_spiral',
        'Deep Spiral Net',
        'Deep Tanh + BatchNorm stack tailored for spiral manifolds.',
        [
          makeNode('layer_in', 'Input', 'input', { inputShape: [...inputShape] }, 0),
          makeNode('layer_d1', 'Dense 12', 'dense', { units: 12, activation: 'tanh', initializer: 'xavier', useBias: true }, 1),
          makeNode('layer_bn1', 'BatchNorm', 'batchnorm', { momentum: 0.9, epsilon: 1e-5 }, 2),
          makeNode('layer_d2', 'Dense 10', 'dense', { units: 10, activation: 'tanh', initializer: 'xavier', useBias: true }, 3),
          makeNode('layer_d3', 'Dense 8', 'dense', { units: 8, activation: 'tanh', initializer: 'xavier', useBias: true }, 4),
          makeNode(
            'layer_out',
            'Output',
            'output',
            {
              units: outputDim,
              activation: task === 'regression' ? 'linear' : task === 'multiclass' ? 'softmax' : 'sigmoid',
              initializer: 'xavier',
              useBias: true,
            },
            5
          ),
        ],
        task
      ),
  },
  {
    id: 'regularized_relu',
    name: 'Regularized ReLU + Dropout',
    description: 'Modern ReLU architecture with dropout regularization for noisy datasets.',
    recommendedDataset: 'moons',
    recommendedLR: 0.02,
    build: (inputShape, outputDim, task) =>
      createGraphFromNodes(
        'arch_reg_relu',
        'Regularized ReLU Net',
        'He-initialized Leaky ReLU network with inverted dropout.',
        [
          makeNode('layer_in', 'Input', 'input', { inputShape: [...inputShape] }, 0),
          makeNode('layer_d1', 'Dense 10', 'dense', { units: 10, activation: 'leaky_relu', alpha: 0.05, initializer: 'he', useBias: true }, 1),
          makeNode('layer_drop1', 'Dropout 0.15', 'dropout', { rate: 0.15 }, 2),
          makeNode('layer_d2', 'Dense 8', 'dense', { units: 8, activation: 'leaky_relu', alpha: 0.05, initializer: 'he', useBias: true }, 3),
          makeNode(
            'layer_out',
            'Output',
            'output',
            {
              units: outputDim,
              activation: task === 'regression' ? 'linear' : task === 'multiclass' ? 'softmax' : 'sigmoid',
              initializer: 'xavier',
              useBias: true,
            },
            4
          ),
        ],
        task
      ),
  },
  {
    id: 'linear_probe',
    name: 'Linear Baseline (No Hidden)',
    description: 'Single-layer hyperplane model to demonstrate linear separability limits.',
    recommendedDataset: 'linear',
    recommendedLR: 0.05,
    build: (inputShape, outputDim, task) =>
      createGraphFromNodes(
        'arch_linear',
        'Linear Baseline',
        'Direct affine map from input features to output head.',
        [
          makeNode('layer_in', 'Input', 'input', { inputShape: [...inputShape] }, 0),
          makeNode(
            'layer_out',
            'Output',
            'output',
            {
              units: outputDim,
              activation: task === 'regression' ? 'linear' : task === 'multiclass' ? 'softmax' : 'sigmoid',
              initializer: 'xavier',
              useBias: true,
            },
            1
          ),
        ],
        task
      ),
  },
  {
    id: 'spatial_convnet',
    name: 'Spatial ConvNet (Conv2D → Pool)',
    description: 'True 2D convolutional pipeline for the 6×6 2D Pattern Grid dataset.',
    recommendedDataset: 'spatial_grid',
    recommendedLR: 0.02,
    build: (_inputShape, outputDim, task) =>
      createGraphFromNodes(
        'arch_convnet',
        'Spatial ConvNet',
        'Conv2D feature extractor, MaxPool2D downsampling, Flatten, and Dense head.',
        [
          makeNode('layer_in', 'Input Grid', 'input', { inputShape: [6, 6, 1] }, 0),
          makeNode(
            'layer_conv1',
            'Conv2D 4×3×3',
            'conv2d',
            { filters: 4, kernelSize: 3, stride: 1, padding: 'same', activation: 'relu', useBias: true, initializer: 'he' },
            1
          ),
          makeNode('layer_pool1', 'MaxPool 2×2', 'maxpool2d', { poolSize: 2, stride: 2 }, 2),
          makeNode('layer_flat', 'Flatten', 'flatten', {}, 3),
          makeNode('layer_d1', 'Dense 8', 'dense', { units: 8, activation: 'relu', initializer: 'he', useBias: true }, 4),
          makeNode(
            'layer_out',
            'Output',
            'output',
            {
              units: outputDim,
              activation: task === 'regression' ? 'linear' : task === 'multiclass' ? 'softmax' : 'sigmoid',
              initializer: 'xavier',
              useBias: true,
            },
            5
          ),
        ],
        task
      ),
  },
];
