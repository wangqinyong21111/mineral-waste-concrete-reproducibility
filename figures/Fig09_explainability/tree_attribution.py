"""Exact path-dependent Shapley values from leaf-wise polynomial integration.

For a leaf ℓ and feature j, a[ℓ,j] is the product of the path's branch
probabilities when j is unknown. b[ℓ,j] indicates whether a given observation
satisfies all path splits on j. Missing features use a, known features use b.
The Shapley marginal for i is computed as a Gauss–Legendre integral of
(b_i-a_i) times the product of (1-t)*a_j+t*b_j over j other than i.
This integrates the tree's exact path-dependent coalition game and does not
need a background matrix. See https://doi.org/10.1038/s42256-019-0138-9.
"""
import math

import numpy as np


def leaf_paths(tree, dimensions):
    weights = tree.weighted_n_node_samples
    stack = [(0, np.ones(dimensions), np.full(dimensions, -np.inf),
              np.full(dimensions, np.inf))]
    leaves = []
    while stack:
        node, absent, lo, hi = stack.pop()
        left, right = tree.children_left[node], tree.children_right[node]
        if left == right:
            leaves.append((absent, lo, hi, tree.value[node, 0, 0]))
            continue
        j, cut = tree.feature[node], tree.threshold[node]
        for child, left_branch in [(left, True), (right, False)]:
            a, lower, upper = absent.copy(), lo.copy(), hi.copy()
            a[j] *= weights[child] / weights[node]
            if left_branch:
                upper[j] = min(upper[j], cut)
            else:
                lower[j] = max(lower[j], cut)
            stack.append((child, a, lower, upper))
    return tuple(np.stack(values) for values in zip(*leaves))


def tree_values(tree, matrix, quadrature):
    absent, lower, upper, responses = leaf_paths(tree, matrix.shape[1])
    known = (matrix[:, None, :] > lower) & (matrix[:, None, :] <= upper)
    difference = known - absent
    total = np.zeros_like(matrix, dtype=np.float64)
    for node, weight in zip(*quadrature):
        product_terms = (1 - node) * absent + node * known
        leaf_weight = product_terms.prod(axis=2) * responses
        total += weight * np.einsum("ul,ulf->uf", leaf_weight, difference / product_terms)
    return total


def exact_values(model, frame):
    # Match scikit-learn tree input precision before evaluating split decisions.
    matrix = frame.to_numpy(dtype=np.float32)
    dimensions = matrix.shape[1]
    nodes, weights = np.polynomial.legendre.leggauss((dimensions + 1) // 2)
    quadrature = ((nodes + 1) / 2, weights / 2)
    values = np.zeros_like(matrix, dtype=np.float64)
    base = 0.0
    for estimator in model.estimators_:
        values += tree_values(estimator.tree_, matrix, quadrature)
        base += estimator.tree_.value[0, 0, 0]
    count = len(model.estimators_)
    return values / count, base / count


def enumerate_check(tree, observation):
    """Compare integral attributions against all 2**M coalitions for one tree."""
    matrix = np.asarray(observation, dtype=np.float32)[None, :]
    dimensions = matrix.shape[1]
    indices = np.arange(2**dimensions)
    bits = 2 ** np.arange(dimensions)
    registered = (indices[:, None] & bits) > 0
    values = np.zeros(len(indices))
    for index, mask in enumerate(registered):
        stack = [(0, 1.0)]
        subtotal = 0.0
        while stack:
            node, weight = stack.pop()
            left, right = tree.children_left[node], tree.children_right[node]
            if left == right:
                subtotal += weight * tree.value[node, 0, 0]
                continue
            j, split = tree.feature[node], tree.threshold[node]
            if mask[j]:
                stack.append((left if matrix[0, j] <= split else right, weight))
            else:
                counts = tree.weighted_n_node_samples
                stack.append((left, weight * counts[left] / counts[node]))
                stack.append((right, weight * counts[right] / counts[node]))
        values[index] = subtotal
    sizes = registered.sum(axis=1)
    expected = []
    for j in range(dimensions):
        exclude = indices[~registered[:, j]]
        weights = [1 / (dimensions * math.comb(dimensions - 1, int(n))) for n in sizes[exclude]]
        expected.append(np.dot(weights, values[exclude + bits[j]] - values[exclude]))
    nodes, weights = np.polynomial.legendre.leggauss((dimensions + 1) // 2)
    integrated = tree_values(tree, matrix, ((nodes + 1) / 2, weights / 2))[0]
    return float(np.max(np.abs(np.asarray(expected) - integrated)))
