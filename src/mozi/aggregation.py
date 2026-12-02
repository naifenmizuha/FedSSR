from functools import lru_cache
import math
from collections.abc import Callable
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
import torch
from torch import Tensor
from sklearn.mixture import GaussianMixture
import numpy as np
from loguru import logger
def aggregate(grads: Tensor, method: str, **kwargs) -> Tensor:
    """Aggregate multiple gradients
    
    Args:
        grads: Gradient tensor with shape (n_clients, *grad_shape)
        method: Name of the aggregation method
        **kwargs: Additional parameters depending on the specific aggregation method
    
    Returns:
        Aggregated gradient
    """
    match method:
        case 'aion':
            return aion(grads, **kwargs)
        case 'fedgt':
            return fedgt(grads, **kwargs)
        case 'fedavg':
            return fedavg(grads)
        case 'weighted':
            return weighted_fedavg(grads, **kwargs)
        case 'trimmed_mean':
            return trimmed_mean(grads, **kwargs)
        case 'krum':
            return krum(grads)
        case 'median':
            return median(grads)
        case 'collude':
            return collude(grads, **kwargs)
        case 'random':
            return random(grads)
        case "gmm":
            return gmm_md(grads)
        case _:
            raise ValueError(f"Aggregation Method Not Found: {method}")

def aion(
    grads: Tensor,
    *,
    state: dict,
    initial_bound: float,
    reduction: str = "sum",
    initial_gradient: Tensor | None = None,
    beta: float = 0.2,
    hmax: int = 2**31 - 1,
    decimal_places: int | None = 6,
    generator: torch.Generator | None = None,
    raw_masks: Tensor | None = None,
    reconstruction_error: Tensor | None = None,
) -> Tensor:
    """Numerical simulation of Aion MGF and DMC/DMR (Algorithms 6--8).

    Simulates HPRF outputs using uniform nonnegative integers, not cryptography.
    Filter y_i = g_i + alpha*h_i; reconstruct only retained clients' mask sum;
    subtract it and evolve the bound using ||x||_2 + alpha*||H||_inf.
    ``raw_masks`` may supply integer HPRF outputs for controlled experiments.

    DMC scales integers by 10**(decimal_places + ceil(log10(2*q))). DMR
    simulates sum(h_i)-H=e, |e|<=q_valid-1, then rounds the recovered sum.
    Uniform error sampling is a simulation convention, not an LWE error law.
    Set decimal_places=None for ideal error-corrected arithmetic (still masked).
    Otherwise inputs are first rounded to the configured decimal grid. Six
    decimals and hmax=2**31-1 are simulation defaults, not paper parameters.

    First call requires initial_gradient (x_0); subsequent calls use the previous
    recovered output's infinity norm. Initial bound is used for two rounds;
    a zero history denominator leaves it unchanged. ``sum`` follows Algorithm 6;
    ``mean`` divides both recovered gradient and reconstructed mask by the same
    accepted count for history. State is per aggregation stream, versioned, and
    updated only on success. Failed calls can still advance the random generator.
    """
    if (grads.ndim < 2 or grads.shape[0] == 0 or grads[0].numel() == 0
            or not grads.is_floating_point()):
        raise ValueError("Aion expects nonempty floating-point client updates")
    if not isinstance(state, dict):
        raise ValueError("Aion requires a persistent state dict")
    if not math.isfinite(initial_bound) or initial_bound <= 0:
        raise ValueError("Aion initial_bound must be finite and positive")
    if reduction not in ("sum", "mean"):
        raise ValueError("Aion reduction must be 'sum' or 'mean'")
    if not math.isfinite(beta) or not 0 < beta < 1:
        raise ValueError("Aion beta must be in (0, 1)")
    if type(hmax) is not int or not 1 <= hmax <= 2**53 - 1:
        raise ValueError("Aion hmax must be an integer in [1, 2**53-1]")
    if decimal_places is not None and (type(decimal_places) is not int or not 0 <= decimal_places <= 12):
        raise ValueError("Aion decimal_places must be None or an integer in [0, 12]")
    signature = ("masked-v2", tuple(grads.shape[1:]), reduction, float(initial_bound),
                 beta, hmax, decimal_places)
    if state and state.get("signature") != signature:
        raise ValueError("Aion state belongs to a different aggregation configuration")
    if not state:
        if (initial_gradient is None or initial_gradient.shape != grads.shape[1:]
                or not initial_gradient.is_floating_point()
                or not torch.isfinite(initial_gradient).all()):
            raise ValueError("First Aion round requires a finite initial_gradient matching update shape")
        previous_linf = float(initial_gradient.detach().abs().max())
    else:
        if initial_gradient is not None:
            raise ValueError("Pass initial_gradient only when starting a new Aion state")
        previous_linf = state["previous_linf"]
    history = state.get("score_history", ())
    bound = state.get("bound", float(initial_bound))
    if (len(history) > 2 or any(not math.isfinite(x) or x < 0 for x in history)
            or not math.isfinite(bound) or bound < 0
            or not math.isfinite(previous_linf) or previous_linf < 0):
        raise ValueError("Invalid Aion bound/history")
    if len(history) == 2 and history[0] > 0:
        bound *= history[1] / history[0]
    if not math.isfinite(bound):
        raise ValueError("Aion evolving bound overflowed")
    # All numerical masking operations use float64; preserve output dtype/device.
    values = grads.detach().to(torch.float64)
    if decimal_places is not None:
        values = torch.round(values, decimals=decimal_places)
    extra_digits = math.ceil(math.log10(2 * grads.shape[0]))
    scale = 1.0 if decimal_places is None else 10.0**(decimal_places + extra_digits)
    effective_hmax = hmax / scale
    alpha = beta * previous_linf / effective_hmax
    if not math.isfinite(alpha):
        raise ValueError("Aion mask scaling overflowed")
    if raw_masks is None:
        raw = torch.randint(hmax + 1, grads.shape, device=grads.device,
                            generator=generator, dtype=torch.int64).to(torch.float64)
    else:
        if raw_masks.shape != grads.shape or raw_masks.is_complex():
            raise ValueError("Aion raw_masks must match client update shape")
        raw = raw_masks.detach().to(device=grads.device, dtype=torch.float64)
        if (not torch.isfinite(raw).all() or (raw < 0).any()
                or (raw > hmax).any() or (raw != raw.round()).any()):
            raise ValueError("Aion raw_masks must contain integers in [0, hmax]")
    masks = raw / scale
    masked = values + alpha * masks
    flat = masked.reshape(grads.shape[0], -1)
    norms = torch.linalg.vector_norm(flat, dim=1)
    keep = torch.isfinite(flat).all(dim=1) & torch.isfinite(norms) & (norms <= bound)
    if not keep.any():
        raise ValueError("Aion rejected all client updates; state was not advanced")
    count = int(keep.sum())
    if decimal_places is None:
        if reconstruction_error is not None:
            raise ValueError("reconstruction_error requires decimal_places for DMC/DMR")
        error = torch.zeros_like(values[0])
    elif reconstruction_error is None:
        error = torch.randint(-(count - 1), count, grads.shape[1:], device=grads.device,
                              generator=generator, dtype=torch.int64).to(torch.float64)
    else:
        if reconstruction_error.shape != grads.shape[1:] or reconstruction_error.is_complex():
            raise ValueError("Aion reconstruction_error must match one update's shape")
        error = reconstruction_error.detach().to(device=grads.device, dtype=torch.float64)
        if (not torch.isfinite(error).all() or (error.abs() > count - 1).any()
                or (error != error.round()).any()):
            raise ValueError("Aion reconstruction_error must be integer with abs <= accepted_count-1")
    # Simulate reconstructed HPRF output, including the paper's sum(h_i)-H=e.
    reconstructed_mask = masks[keep].sum(dim=0) - error / scale
    recovered = masked[keep].sum(dim=0) - alpha * reconstructed_mask
    if decimal_places is not None:
        recovered = torch.round(recovered, decimals=decimal_places)
    divisor = count if reduction == "mean" else 1
    result = (recovered / divisor).to(grads.dtype)
    norm = float(torch.linalg.vector_norm(result.detach().reshape(-1).to(torch.float64)))
    mask_linf = float((reconstructed_mask / divisor).abs().max())
    score = norm + alpha * mask_linf
    if not torch.isfinite(result).all() or not math.isfinite(score):
        raise ValueError("Aion aggregated update overflowed; state was not advanced")
    state.update(signature=signature, bound=bound,
                 score_history=(*history, score)[-2:],
                 previous_linf=float(result.detach().abs().max()),
                 alpha=alpha, mask_linf=mask_linf, gradient_norm=norm,
                 accepted_count=count, extra_digits=extra_digits,
                 round=state.get("round", 0) + 1,
                 keep=keep.detach().clone(), norms=norms.detach().clone())
    return result


def fedavg(grads: Tensor) -> Tensor:
    """Implement Federated Averaging (FedAvg) aggregation
    
    Args:
        grads: Gradient tensor with shape (n_clients, *grad_shape)
    
    Returns:
        Aggregated gradient
    """
    return grads.mean(dim=0)

def weighted_fedavg(grads: Tensor, weights: Tensor) -> Tensor:
    if torch.all(weights == 0):
        weights = torch.ones_like(weights)
    weights = weights / (weights.sum() + 1e-8)
    return (grads * weights.unsqueeze(1)).sum(dim=0)

def trimmed_mean(grads: Tensor, prop: float = 0.8) -> Tensor:
    """Implement trimmed mean aggregation
    
    Args:
        grads: Gradient tensor with shape (n_clients, *grad_shape)
        prop: Proportion of gradients to keep, default is 0.8
    
    Returns:
        Aggregated gradient
    """
    k = int(grads.shape[0] * (1 - prop) / 2)  # Trim k values from both ends
    sorted_grads, _ = torch.sort(grads, dim=0)
    trimmed_grads = sorted_grads[k:-k] if k > 0 else sorted_grads
    return trimmed_grads.mean(dim=0)
    
def krum(grads: Tensor) -> Tensor:
    """Implement Krum aggregation
    
    Args:
        grads: Gradient tensor with shape (n_clients, *grad_shape)
    
    Returns:
        Aggregated gradient, selecting the one closest to others
    """
    dist_mat = torch.cdist(grads, grads)  # Calculate Euclidean distances between gradients
    dist_vec = torch.sum(dist_mat, dim=1)  # Sum of distances from each gradient to all others
    target = torch.argmin(dist_vec)  # Select the gradient with minimum distance sum
    return grads[target].squeeze()

def median(grads: Tensor) -> Tensor:
    """Implement median aggregation
    
    Args:
        grads: Gradient tensor with shape (n_clients, *grad_shape)
    
    Returns:
        Aggregated gradient, taking median in each dimension
    """
    return grads.median(dim=0).values

def collude(grads: Tensor, m: int) -> Tensor:
    """Implement collusion aggregation (randomly select from malicious clients)
    
    Args:
        grads: Gradient tensor with shape (n_clients, *grad_shape)
        m: Number of malicious clients
    
    Returns:
        Randomly selected gradient from malicious clients
    """
    idx = torch.randint(0, m, (1,))
    logger.warning(f'Malicious server apply the update from client {idx}')
    return grads[idx].squeeze()

def random(grads: Tensor) -> Tensor:
    """Generate random gradient
    
    Args:
        grads: Gradient tensor with shape (n_clients, *grad_shape), used for shape information
    
    Returns:
        Random gradient with the same shape as input
    """
    return torch.rand_like(grads[0])

def gmm_md(
    grads: torch.Tensor,
    n_components: int = 2,
    threshold_factor: float = 2.0,
    verbose: bool = True,
):
    num_users, grad_dim = grads.shape
    
    if num_users < n_components:
        if verbose:
            print(f"Warning: Number of users ({num_users}) is less than GMM components ({n_components}). Aggregating all gradients.")
        return torch.mean(grads, dim=0)

    grads_np = grads.cpu().numpy()
    
    gmm = GaussianMixture(n_components=n_components, covariance_type='diag', random_state=42)
    gmm.fit(grads_np)
    
    benign_idx = np.argmax(gmm.weights_)
    if verbose:
        print(f"Benign cluster identified as index: {benign_idx} (Weight: {gmm.weights_[benign_idx]:.2f})")
        
    labels = gmm.predict(grads_np)
    mahalanobis_dists = np.zeros(num_users)
    
    for k in range(n_components):
        indices = np.where(labels == k)[0]
        if len(indices) == 0:
            continue
        
        diff = grads_np[indices,:] - gmm.means_[k]
        sq_dists = np.sum(diff**2 * gmm.precisions_[k], axis=1)
        mahalanobis_dists[indices] = np.sqrt(sq_dists)
        
    dists_in_benign_cluster = mahalanobis_dists[labels == benign_idx]
    
    if len(dists_in_benign_cluster) == 0:
        if verbose:
            print("Warning: Benign cluster is empty. Cannot determine threshold. Returning zero vector.")
        return torch.zeros(grad_dim, device=grads.device, dtype=grads.dtype)
    
    mean_md = np.mean(dists_in_benign_cluster)
    std_md = np.std(dists_in_benign_cluster)
    threshold = mean_md + threshold_factor * std_md
    if verbose:
        print(f"Calculated dynamic threshold T = {threshold:.4f} (Mean MD: {mean_md:.4f}, Std MD: {std_md:.4f})")

    # --- 5. 确定良性梯度的索引 ---
    benign_mask = (labels == benign_idx) & (mahalanobis_dists < threshold)
    benign_indices = np.where(benign_mask)[0]
    
    num_benign = len(benign_indices)
    
    if verbose:
        print(f"Audit complete. Found {num_benign} benign gradients, filtered out {num_users - num_benign}.")

    # --- 6. 聚合良性梯度 ---
    if num_benign > 0:
        benign_gradients = grads[benign_indices]
        aggregated_gradient = torch.mean(benign_gradients, dim=0)
    else:
        if verbose:
            print("Warning: All gradients were filtered out. Returning a zero vector.")
        aggregated_gradient = torch.zeros(grad_dim, device=grads.device, dtype=grads.dtype)

    return aggregated_gradient


def fedgt_design(n_clients: int) -> str:
    if n_clients == 15:
        return "bch15-author"
    if n_clients == 30:
        return "cyclic30-author"
    if n_clients == 31:
        return "bch31-preprint"
    if 5 <= n_clients < 15:
        return "bch15-shortened"
    if 15 < n_clients < 30:
        return "cyclic30-shortened"
    if 31 < n_clients <= 63:
        return "bch63" if n_clients == 63 else "bch63-shortened"
    if 63 < n_clients <= 127:
        return "bch127" if n_clients == 127 else "bch127-shortened"
    raise ValueError("FedGT supports 5 to 127 clients")


def fedgt_assignment(n_clients: int = 15) -> np.ndarray:
    """One overlapping assignment matrix with one column per real client."""
    design = fedgt_design(n_clients)
    family = design.split("-")[0]
    # Shift the reciprocal check polynomial of each cyclic code. The 15 and
    # 30 checks are from the TIFS implementation, and 31 from the preprint.
    # The longer primitive double-error-correcting BCH codes use x^6+x+1
    # and x^7+x+1 to define their respective binary extension fields.
    checks = {
        "bch15": (8, 0x8B),
        "cyclic30": (12, 0x45051),
        "bch31": (10, 0x2527AB),
        "bch63": (12, 0x9E68C6FC93AC5),
        "bch127": (14, 0x2DC5A6951F11D37F612041CB0FE45),
    }
    n_tests, polynomial = checks[family]
    columns = range(n_clients)
    matrix = np.array([
        [(polynomial << row) >> column & 1 for column in columns]
        for row in range(n_tests)
    ], dtype=np.uint8)
    return matrix[matrix.any(axis=1)]


@lru_cache(maxsize=16)
def _fedgt_trellis(size):
    matrix = fedgt_assignment(size)
    n_tests = len(matrix)
    states = np.arange(1 << n_tests)
    bits = (states[:, None] >> np.arange(n_tests)) & 1
    columns = (1 << np.arange(n_tests)) @ matrix
    transitions = states[None, :] | columns[:, None]
    negatives = n_tests - bits.sum(axis=1)
    # Count patterns at each OR syndrome, grouped by number of malicious
    # clients. This yields Eqs. (4) and (15) without enumerating 2**size.
    counts = np.zeros((size + 1, len(states)))
    counts[0, 0] = 1
    for depth, dest in enumerate(transitions, start=1):
        for k in range(depth, 0, -1):
            counts[k] += np.bincount(dest, weights=counts[k - 1], minlength=len(states))
    probabilities = counts / np.array([math.comb(size, k) for k in range(size + 1)], dtype=float)[:, None]
    max_count = int(np.flatnonzero(probabilities[:, -1] <= 0.20)[-1])
    lookup = [
        np.bincount(negatives, weights=row, minlength=n_tests + 1)
        for row in probabilities[:max_count + 1]
    ]
    counts_by_negative = np.argmax(lookup, axis=0)
    # Author release uses explicit tables at these two sizes.
    if size == 15:
        counts_by_negative = np.array([5, 5, 5, 4, 3, 3, 2, 1, 0])
    elif size == 30:
        counts_by_negative = np.array([8, 8, 8, 8, 7, 6, 5, 5, 4, 3, 2, 1, 0])
    return transitions, bits, counts_by_negative


def fedgt_decode(tests, crossover: float = 0.05, *, size=15):
    """FedGT-n_hat_m forward-backward decoder with the paper's OR trellis."""
    tests = np.asarray(tests)
    n_tests = len(fedgt_assignment(size))
    if tests.shape != (n_tests,) or not np.isin(tests, [0, 1]).all():
        raise ValueError(f"FedGT needs {n_tests} binary test outcomes")
    if not 0 < crossover < 0.5:
        raise ValueError("fedgt_crossover must be between 0 and 0.5")
    transitions, bits, lookup = _fedgt_trellis(size)
    estimated = int(lookup[np.sum(tests == 0)])
    keep = np.ones(size, dtype=bool)
    if estimated == 0:
        return keep, estimated, np.full(size, np.inf)

    prevalence = estimated / size
    clean_prior = 1 - prevalence
    errors = (bits != tests).sum(axis=1)
    backward = crossover**errors * (1 - crossover)**(n_tests - errors)
    forward = np.zeros((size, len(bits)))
    forward[0, 0] = 1
    for i, dest in enumerate(transitions[:-1]):
        forward[i + 1] = (clean_prior * forward[i]
                          + prevalence * np.bincount(dest, weights=forward[i], minlength=len(bits)))
    llrs = np.empty(size)
    for i in range(size - 1, -1, -1):
        positive = backward[transitions[i]]
        clean_mass = clean_prior * np.dot(forward[i], backward)
        malicious_mass = prevalence * np.dot(forward[i], positive)
        llrs[i] = np.log(clean_mass) - np.log(malicious_mass)
        backward = clean_prior * backward + prevalence * positive
    # Eq. (17): remove exactly n_hat_m clients, breaking ties by column order.
    keep[np.argsort(llrs, kind="stable")[:estimated]] = False
    return keep, estimated, llrs


def fedgt_group_tests(utilities, features, group_size=4, silhouette_threshold=0.6):
    """PCA + k-means, silhouette gate and centroid Dunn index (Sec. IV-C)."""
    utilities = np.asarray(utilities, dtype=np.float64)
    features = np.asarray(features, dtype=np.float64)
    n_tests = len(utilities)
    if (utilities.shape != (n_tests,) or n_tests < 3 or features.ndim != 2
            or features.shape[0] != n_tests or features.shape[1] == 0):
        raise ValueError("FedGT needs matching utilities and feature vectors for at least three pools")
    if not np.isfinite(utilities).all() or not np.isfinite(features).all():
        raise ValueError("FedGT group evaluations must be finite")
    if not -1 <= silhouette_threshold <= 1:
        raise ValueError("silhouette_threshold must be in [-1, 1]")
    centered = features - features.mean(axis=0)
    pc = (PCA(n_components=1, svd_solver="full").fit_transform(centered)[:, 0]
          if np.any(centered) else np.zeros(n_tests))
    points = np.column_stack([utilities, pc])
    candidates = []
    # PCA roundoff must not turn duplicate pools into extra distinct clusters.
    scale = max(float(np.abs(points).max()), 1.0)
    distinct = len(np.unique(np.round(points / scale, decimals=12), axis=0))
    max_k = min(group_size + 1, n_tests - 1, distinct)
    distances = ((points[:, None] - points[None, :]) ** 2).sum(axis=2)
    for k in range(2, max_k + 1):
        km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(points)
        labels = km.labels_
        if len(np.unique(labels)) != k:
            continue
        score = silhouette_score(points, labels, metric="euclidean")
        centers = km.cluster_centers_
        between = ((centers[:, None] - centers[None, :]) ** 2).sum(axis=2)
        np.fill_diagonal(between, np.inf)
        diameter = max(distances[np.ix_(labels == c, labels == c)].max() for c in range(k))
        dunn = between.min() / max(diameter, np.finfo(float).eps)
        candidates.append((dunn, score, labels))
    if not candidates or max(c[1] for c in candidates) < silhouette_threshold:
        return np.zeros(n_tests, dtype=np.uint8)
    labels = max(candidates, key=lambda c: c[0])[2]
    means = [utilities[labels == c].mean() for c in range(labels.max() + 1)]
    if means.count(max(means)) == 1:
        benign = int(np.argmax(means))
    else:
        # The reference code compares the clusters at the extremes of PCA.
        clusters = range(len(means))
        ordered = sorted(clusters, key=lambda c: pc[labels == c].mean())
        left, right = ordered[0], ordered[-1]
        ranks = [(means[c], int((labels == c).sum())) for c in (left, right)]
        if ranks[0] == ranks[1]:
            return np.zeros(n_tests, dtype=np.uint8)
        benign = left if ranks[0] > ranks[1] else right
    return (labels != benign).astype(np.uint8)


def fedgt(
    grads: Tensor,
    evaluate_group: Callable[[Tensor], tuple[float, np.ndarray]] | None = None,
    *,
    state: dict | None = None,
    crossover: float = 0.05,
    silhouette_threshold: float = 0.6,
    client_order: np.ndarray | None = None,
    client_weights: Tensor | None = None,
) -> Tensor:
    """FedGT-n_hat_m client aggregation; group sums are simulated in plaintext.

    evaluate_group receives an averaged update and returns validation accuracy
    (larger is better) and flattened final-layer weights. It must evaluate the
    round's global weights PLUS that update, without changing client states.
    Pass a persistent state dict to retain excluded clients after one detection.
    """
    if grads.ndim != 2 or grads.shape[1] == 0 or not grads.is_floating_point():
        raise ValueError("FedGT expects floating-point flattened client updates")
    n_clients = grads.shape[0]
    matrix = fedgt_assignment(n_clients)
    if client_weights is None:
        client_weights = grads.new_ones(n_clients)
    if not torch.isfinite(grads).all():
        raise ValueError("FedGT updates must be finite")
    if state is not None and "keep" in state:
        keep = np.asarray(state["keep"], dtype=bool)
        if keep.shape != (n_clients,) or not keep.any():
            raise ValueError("Invalid FedGT retained-client mask")
    else:
        if evaluate_group is None:
            raise ValueError("FedGT requires an independent clean validation evaluator")
        order = np.arange(n_clients) if client_order is None else client_order
        with torch.no_grad():
            evaluations = []
            for row in matrix:
                pool = np.zeros(n_clients, dtype=bool)
                pool[order] = row
                weights = client_weights * torch.as_tensor(pool, device=grads.device)
                evaluations.append(evaluate_group((weights / weights.sum()) @ grads))
        utilities, features = zip(*evaluations)
        tests = fedgt_group_tests(utilities, features, group_size=int(matrix.sum(axis=1).max()),
                                  silhouette_threshold=silhouette_threshold)
        keep_sorted, estimated, llrs_sorted = fedgt_decode(tests, crossover, size=n_clients)
        keep, llrs = np.empty_like(keep_sorted), np.empty_like(llrs_sorted)
        keep[order], llrs[order] = keep_sorted, llrs_sorted
        logger.info("FedGT: estimated_malicious={}, excluded={}", estimated, np.flatnonzero(~keep).tolist())
        if state is not None:
            state.update(keep=keep, tests=tests, estimated_malicious=estimated, llrs=llrs,
                         utilities=list(utilities), client_order=order.tolist())
    weights = client_weights * torch.as_tensor(keep, device=grads.device)
    return (weights / weights.sum()) @ grads
