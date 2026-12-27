import type {
  ComputationalGraph,
  HotSwapImpact,
  LayerNode,
  ModelSummary,
  TensorShape,
  ValidationIssue,
} from '../domain/types';
import { LAYER_REGISTRY } from './layers';
import { shapeSize, shapesEqual } from './tensor';

/**
 * Validates DAG connectivity, detects cycles, infers tensor shapes,
 * computes parameter counts, FLOPs, and estimated memory usage.
 */
export function validateAndInferGraph(graph: ComputationalGraph): {
  graph: ComputationalGraph;
  summary: ModelSummary;
} {
  const issues: ValidationIssue[] = [];
  const nodeMap = new Map<string, LayerNode>();
  const clonedNodes: LayerNode[] = graph.nodes.map((n) => ({
    ...n,
    params: { ...n.params },
    position: { ...n.position },
    error: undefined,
  }));
  clonedNodes.forEach((n) => nodeMap.set(n.id, n));

  const incoming = new Map<string, string[]>();
  const outgoing = new Map<string, string[]>();
  clonedNodes.forEach((n) => {
    incoming.set(n.id, []);
    outgoing.set(n.id, []);
  });

  for (const edge of graph.edges) {
    if (!nodeMap.has(edge.source) || !nodeMap.has(edge.target)) {
      issues.push({
        severity: 'error',
        edgeId: edge.id,
        code: 'DANGLING_EDGE',
        message: 'Connection references a layer that no longer exists.',
      });
      continue;
    }
    if (edge.source === edge.target) {
      issues.push({
        severity: 'error',
        edgeId: edge.id,
        code: 'SELF_LOOP',
        message: `Layer "${nodeMap.get(edge.source)?.name}" cannot connect to itself.`,
      });
      continue;
    }
    incoming.get(edge.target)!.push(edge.source);
    outgoing.get(edge.source)!.push(edge.target);
  }

  const inputNodes = clonedNodes.filter((n) => n.type === 'input');
  const outputNodes = clonedNodes.filter((n) => n.type === 'output');

  if (inputNodes.length === 0) {
    issues.push({
      severity: 'error',
      code: 'MISSING_INPUT',
      message: 'Graph must contain an Input layer.',
      suggestion: 'Add an Input layer as the entry point.',
    });
  } else if (inputNodes.length > 1) {
    issues.push({
      severity: 'error',
      code: 'MULTIPLE_INPUTS',
      message: 'This execution engine supports a single Input layer.',
    });
  }

  if (outputNodes.length === 0) {
    issues.push({
      severity: 'error',
      code: 'MISSING_OUTPUT',
      message: 'Graph must contain an Output head layer.',
      suggestion: 'Add an Output layer at the end of the pipeline.',
    });
  } else if (outputNodes.length > 1) {
    issues.push({
      severity: 'error',
      code: 'MULTIPLE_OUTPUTS',
      message: 'This execution engine supports a single Output layer.',
    });
  }

  // Kahn's topological sort for cycle detection
  const inDegree = new Map<string, number>();
  clonedNodes.forEach((n) => inDegree.set(n.id, (incoming.get(n.id) ?? []).length));
  const queue: string[] = [];
  inDegree.forEach((deg, id) => {
    if (deg === 0) queue.push(id);
  });

  const orderedNodeIds: string[] = [];
  while (queue.length > 0) {
    const id = queue.shift()!;
    orderedNodeIds.push(id);
    for (const next of outgoing.get(id) ?? []) {
      const nextDeg = (inDegree.get(next) ?? 0) - 1;
      inDegree.set(next, nextDeg);
      if (nextDeg === 0) queue.push(next);
    }
  }

  if (orderedNodeIds.length !== clonedNodes.length) {
    issues.push({
      severity: 'error',
      code: 'CYCLE_DETECTED',
      message: 'Graph contains a directed cycle. Feedforward models must be acyclic (DAG).',
      suggestion: 'Remove backward connections so data flows strictly from Input to Output.',
    });
  }

  // Sequential chain validation (current execution kernel requires connected chain from Input to Output)
  for (const n of clonedNodes) {
    const inc = incoming.get(n.id) ?? [];
    const out = outgoing.get(n.id) ?? [];
    if (n.type !== 'input' && inc.length === 0) {
      n.error = 'Disconnected input';
      issues.push({
        severity: 'error',
        nodeId: n.id,
        code: 'DISCONNECTED_NODE',
        message: `Layer "${n.name}" has no incoming connection.`,
        suggestion: 'Connect an upstream layer to this node.',
      });
    }
    if (n.type !== 'output' && out.length === 0) {
      n.error = n.error ?? 'Disconnected output';
      issues.push({
        severity: 'warning',
        nodeId: n.id,
        code: 'DEAD_END_NODE',
        message: `Layer "${n.name}" does not connect to any downstream layer.`,
      });
    }
    if (inc.length > 1) {
      n.error = 'Multiple inputs unsupported';
      issues.push({
        severity: 'error',
        nodeId: n.id,
        code: 'MULTI_INPUT',
        message: `Layer "${n.name}" has ${inc.length} incoming edges. Use a single sequential path.`,
      });
    }
    if (out.length > 1) {
      issues.push({
        severity: 'error',
        nodeId: n.id,
        code: 'BRANCHING_UNSUPPORTED',
        message: `Layer "${n.name}" branches to ${out.length} layers. Keep one primary execution path.`,
      });
    }
  }

  let totalParams = 0;
  let trainableParams = 0;
  let nonTrainableParams = 0;
  let totalFlops = 0;
  let isSpatial = false;

  // Walk from Input following the ordered chain
  const activeChain: string[] = [];
  if (inputNodes.length === 1) {
    let currId: string | undefined = inputNodes[0].id;
    const visited = new Set<string>();
    while (currId && !visited.has(currId)) {
      visited.add(currId);
      activeChain.push(currId);
      const nextList: string[] = outgoing.get(currId) ?? [];
      currId = nextList.length === 1 ? nextList[0] : undefined;
    }
  }

  const shapeWalkIds = activeChain.length > 0 ? activeChain : orderedNodeIds;
  for (const id of shapeWalkIds) {
    const node = nodeMap.get(id);
    if (!node) continue;
    const plugin = LAYER_REGISTRY[node.type];
    const incIds = incoming.get(id) ?? [];
    const prevNode = incIds.length === 1 ? nodeMap.get(incIds[0]) : undefined;
    const inputShape: TensorShape =
      node.type === 'input'
        ? [...(node.params.inputShape ?? [2])]
        : prevNode?.outputShape
          ? [...prevNode.outputShape]
          : [];

    if (inputShape.length === 3) isSpatial = true;

    node.inputShape = inputShape;
    const validationErr = plugin.validateInput(inputShape, node.params);
    if (validationErr) {
      node.error = validationErr;
      issues.push({
        severity: 'error',
        nodeId: node.id,
        code: 'SHAPE_MISMATCH',
        message: `${node.name}: ${validationErr}`,
      });
    }

    const outputShape = plugin.computeOutputShape(inputShape, node.params);
    node.outputShape = outputShape;
    if (outputShape.length === 3) isSpatial = true;

    const counts = plugin.paramCount(inputShape, node.params);
    node.paramCount = counts.trainable + counts.nonTrainable;
    node.flops = plugin.estimateFlops(inputShape, outputShape, node.params);

    trainableParams += counts.trainable;
    nonTrainableParams += counts.nonTrainable;
    totalParams += node.paramCount;
    totalFlops += node.flops;
  }

  // Output reachability check
  if (inputNodes.length === 1 && outputNodes.length === 1) {
    if (!activeChain.includes(outputNodes[0].id)) {
      issues.push({
        severity: 'error',
        nodeId: outputNodes[0].id,
        code: 'OUTPUT_UNREACHABLE',
        message: 'Output layer is not reachable from the Input layer.',
      });
    }
  }

  // Task / Output activation sanity warning
  if (outputNodes.length === 1) {
    const outNode = outputNodes[0];
    if (graph.task === 'multiclass' && outNode.params.activation !== 'softmax') {
      issues.push({
        severity: 'warning',
        nodeId: outNode.id,
        code: 'ACTIVATION_ADVICE',
        message: 'Multiclass classification works best with Softmax on the Output head.',
      });
    }
    if (graph.task === 'regression' && outNode.params.activation === 'sigmoid') {
      issues.push({
        severity: 'warning',
        nodeId: outNode.id,
        code: 'ACTIVATION_ADVICE',
        message: 'Sigmoid output bounds predictions to (0, 1). Use Linear for general regression.',
      });
    }
  }

  const inputShape = inputNodes[0]?.outputShape ?? [2];
  const outputShape = outputNodes[0]?.outputShape ?? [1];
  const hasErrors = issues.some((i) => i.severity === 'error');
  // Float64 weights + gradients + Adam m,v (4x per trainable) + activations estimate
  const estimatedMemoryBytes =
    trainableParams * 8 * 4 + nonTrainableParams * 8 + shapeWalkIds.reduce((acc, id) => {
      const node = nodeMap.get(id);
      return acc + (node?.outputShape ? shapeSize(node.outputShape) * 8 * 32 : 0);
    }, 0);

  return {
    graph: {
      ...graph,
      nodes: clonedNodes,
    },
    summary: {
      isValid: !hasErrors,
      orderedNodeIds: activeChain.length > 0 ? activeChain : orderedNodeIds,
      totalParams,
      trainableParams,
      nonTrainableParams,
      totalFlops,
      estimatedMemoryBytes,
      issues,
      inputShape,
      outputShape,
      task: graph.task,
      isSpatial,
    },
  };
}

/**
 * Analyzes whether changing from `prevGraph` to `nextGraph` can be hot-swapped safely,
 * partially preserving compatible weights, or requires full reinitialization.
 */
export function analyzeArchitectureChange(
  prevGraph: ComputationalGraph,
  nextGraph: ComputationalGraph
): HotSwapImpact {
  const prevRes = validateAndInferGraph(prevGraph);
  const nextRes = validateAndInferGraph(nextGraph);

  if (!nextRes.summary.isValid) {
    return {
      severity: 'requires_reinit',
      preservedLayerIds: [],
      reinitializedLayerIds: nextGraph.nodes.map((n) => n.id),
      removedLayerIds: [],
      reasons: ['Proposed architecture has validation errors that must be resolved before compiling.'],
      recommendation: 'Fix incompatible connections or tensor shapes before applying.',
      canPreserveWeights: false,
    };
  }

  const prevMap = new Map(prevRes.graph.nodes.map((n) => [n.id, n]));
  const nextMap = new Map(nextRes.graph.nodes.map((n) => [n.id, n]));

  const preservedLayerIds: string[] = [];
  const reinitializedLayerIds: string[] = [];
  const removedLayerIds: string[] = [];
  const reasons: string[] = [];

  prevMap.forEach((_node, id) => {
    if (!nextMap.has(id)) {
      removedLayerIds.push(id);
    }
  });

  if (removedLayerIds.length > 0) {
    reasons.push(`${removedLayerIds.length} layer(s) removed from the graph.`);
  }

  let structuralChange = false;
  if (
    prevRes.summary.orderedNodeIds.join('>') !== nextRes.summary.orderedNodeIds.join('>')
  ) {
    structuralChange = true;
    reasons.push('Layer ordering or connectivity changed.');
  }

  for (const nextNode of nextRes.graph.nodes) {
    const prevNode = prevMap.get(nextNode.id);
    if (!prevNode) {
      reinitializedLayerIds.push(nextNode.id);
      reasons.push(`Added layer "${nextNode.name}" (${nextNode.type}).`);
      continue;
    }

    const sameType = prevNode.type === nextNode.type;
    const sameIn = shapesEqual(prevNode.inputShape, nextNode.inputShape);
    const sameOut = shapesEqual(prevNode.outputShape, nextNode.outputShape);
    const sameBias = (prevNode.params.useBias !== false) === (nextNode.params.useBias !== false);
    const sameKernel =
      prevNode.type !== 'conv2d' ||
      (prevNode.params.kernelSize === nextNode.params.kernelSize &&
        prevNode.params.filters === nextNode.params.filters);

    if (sameType && sameIn && sameOut && sameBias && sameKernel) {
      preservedLayerIds.push(nextNode.id);
      if (prevNode.params.activation !== nextNode.params.activation) {
        reasons.push(`Layer "${nextNode.name}" activation changed (${prevNode.params.activation} → ${nextNode.params.activation}); weights remain compatible.`);
      }
      if (prevNode.params.rate !== nextNode.params.rate) {
        reasons.push(`Dropout "${nextNode.name}" rate updated to ${nextNode.params.rate}; no weights affected.`);
      }
      if (prevNode.params.l1 !== nextNode.params.l1 || prevNode.params.l2 !== nextNode.params.l2) {
        reasons.push(`Regularization on "${nextNode.name}" updated live.`);
      }
    } else {
      reinitializedLayerIds.push(nextNode.id);
      if (!sameType) {
        reasons.push(`Layer "${nextNode.name}" changed type (${prevNode.type} → ${nextNode.type}).`);
      } else if (!sameIn || !sameOut) {
        reasons.push(
          `Layer "${nextNode.name}" shape changed (${(prevNode.inputShape ?? []).join('×')}→${(prevNode.outputShape ?? []).join('×')} to ${(nextNode.inputShape ?? []).join('×')}→${(nextNode.outputShape ?? []).join('×')}).`
        );
      } else if (!sameBias) {
        reasons.push(`Layer "${nextNode.name}" bias configuration changed.`);
      } else if (!sameKernel) {
        reasons.push(`Conv2D "${nextNode.name}" kernel dimensions changed.`);
      }
    }
  }

  const trainableAffected = reinitializedLayerIds.some((id) => {
    const n = nextMap.get(id);
    return n && ['dense', 'output', 'conv2d', 'batchnorm'].includes(n.type);
  });

  if (!structuralChange && reinitializedLayerIds.length === 0 && removedLayerIds.length === 0) {
    return {
      severity: 'safe_hot_swap',
      preservedLayerIds,
      reinitializedLayerIds,
      removedLayerIds,
      reasons: reasons.length > 0 ? reasons : ['Compatible parameter update; all weights preserved.'],
      recommendation: 'Safe to hot-swap immediately without losing training progress.',
      canPreserveWeights: true,
    };
  }

  if (preservedLayerIds.some((id) => {
    const n = nextMap.get(id);
    return n && ['dense', 'output', 'conv2d', 'batchnorm'].includes(n.type);
  })) {
    return {
      severity: 'partial_preserve',
      preservedLayerIds,
      reinitializedLayerIds,
      removedLayerIds,
      reasons,
      recommendation: trainableAffected
        ? 'Compatible layer weights can be preserved; affected layers will reinitialize cleanly.'
        : 'All trainable weights remain compatible despite structural edits.',
      canPreserveWeights: true,
    };
  }

  return {
    severity: 'requires_reinit',
    preservedLayerIds,
    reinitializedLayerIds,
    removedLayerIds,
    reasons,
    recommendation: 'No trainable layers match prior shapes. Full reinitialization and retraining recommended.',
    canPreserveWeights: false,
  };
}

/**
 * Convenience helper to rebuild linear sequential edges matching an ordered list of nodes.
 */
export function buildSequentialEdges(nodes: LayerNode[]) {
  const edges = [];
  for (let i = 0; i < nodes.length - 1; i++) {
    edges.push({
      id: `edge_${nodes[i].id}_${nodes[i + 1].id}`,
      source: nodes[i].id,
      target: nodes[i + 1].id,
    });
  }
  return edges;
}

/**
 * Aligns Input and Output layer shapes cleanly with the active dataset spec.
 */
export function alignGraphToDataset(
  graph: ComputationalGraph,
  inputShape: TensorShape,
  outputDim: number,
  task: ComputationalGraph['task']
): ComputationalGraph {
  const nodes = graph.nodes.map((n) => {
    if (n.type === 'input') {
      return { ...n, params: { ...n.params, inputShape: [...inputShape] } };
    }
    if (n.type === 'output') {
      const activation: 'linear' | 'softmax' | 'sigmoid' =
        task === 'regression'
          ? 'linear'
          : task === 'multiclass'
            ? 'softmax'
            : 'sigmoid';
      return {
        ...n,
        params: {
          ...n.params,
          units: outputDim,
          activation,
        },
      };
    }
    return n;
  });
  return {
    ...graph,
    task,
    nodes,
    updatedAt: new Date().toISOString(),
  };
}
