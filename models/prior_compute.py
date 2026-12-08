import math
import os
import time

import numpy as np
import torch

from .statistic_prior import extract_magnitude_features


def _as_float32(array):
    """Store prior features compactly and keep NumPy/Torch dtype conversions stable."""
    return np.asarray(array, dtype=np.float32)


def l2_normalize(features, eps=1e-8):
    """Normalize feature vectors before cosine comparisons."""
    norm = np.linalg.norm(features, axis=-1, keepdims=True)
    return features / (norm + eps)


def cosine_pair_values(features, left_idx, right_idx):
    """Compute cosine similarity for sampled row pairs from a 2D feature matrix."""
    normalized = l2_normalize(features)
    return np.sum(normalized[left_idx] * normalized[right_idx], axis=-1)


def sample_all_pairs(num_samples, num_pairs, rng):
    """Sample row indices for estimating the prior distribution without all-pairs cost."""
    left = rng.randint(0, num_samples, size=num_pairs)
    right = rng.randint(0, num_samples, size=num_pairs)
    return left, right


def _is_dual_prior_features(features):
    """Detect magnitude and delta features kept as separate variables."""
    return features.ndim >= 4 and features.shape[-1] == 2


def _flatten_dual_features(features):
    """Flatten each dual variable separately so each gets its own cosine value."""
    return [
        features[..., variable_idx].reshape(features.shape[0], -1)
        for variable_idx in range(features.shape[-1])
    ]


def _dual_cosine_pair_values(features, left_idx, right_idx):
    """Return one cosine similarity per dual variable for each sampled pair."""
    return np.stack(
        [
            cosine_pair_values(variable_features, left_idx, right_idx)
            for variable_features in _flatten_dual_features(features)
        ],
        axis=1,
    )


def collect_sample_prior_values(features, num_random_pairs, rng):
    """Estimate the sample-level similarity distribution from flattened sequences."""
    left, right = sample_all_pairs(features.shape[0], num_random_pairs, rng)
    if _is_dual_prior_features(features):
        return _dual_cosine_pair_values(features, left, right)

    flat_features = features.reshape(features.shape[0], -1)
    return cosine_pair_values(flat_features, left, right)


def collect_segment_prior_values(features, num_random_pairs, rng):
    """Estimate the segment-level similarity distribution using matched time segments."""
    num_samples, seq_num = features.shape[:2]
    left, right = sample_all_pairs(num_samples, num_random_pairs, rng)
    segment_idx = rng.randint(0, seq_num, size=num_random_pairs)
    if _is_dual_prior_features(features):
        left_features = features[left, segment_idx]
        right_features = features[right, segment_idx]
        values = []
        for variable_idx in range(features.shape[-1]):
            values.append(
                np.sum(
                    l2_normalize(left_features[..., variable_idx])
                    * l2_normalize(right_features[..., variable_idx]),
                    axis=-1,
                )
            )
        return np.stack(values, axis=1)

    left_features = features[left, segment_idx]
    right_features = features[right, segment_idx]
    return np.sum(l2_normalize(left_features) * l2_normalize(right_features), axis=-1)


def _log_gaussian_pdf(values, means, variances, eps=1e-8):
    """Evaluate a diagonal Gaussian density in log space."""
    variances = np.maximum(variances, eps)
    return -0.5 * (np.log(2.0 * np.pi * variances) + ((values - means) ** 2) / variances)


def fit_gaussian_mixture(values, max_iter=200, eps=1e-8):
    """Fit a two-component diagonal Gaussian mixture for prior similarities."""
    values = np.asarray(values, dtype=np.float64)
    if values.ndim == 1:
        values = values.reshape(-1, 1)
        scalar_input = True
    else:
        values = values.reshape(values.shape[0], -1)
        scalar_input = False
    means = np.percentile(values, [25, 75], axis=0).astype(np.float64)
    if np.allclose(means[0], means[1]):
        means = np.stack((values.min(axis=0), values.max(axis=0)), axis=0).astype(np.float64)
    global_var = np.var(values, axis=0) + eps
    variances = np.stack((global_var, global_var), axis=0).astype(np.float64)
    weights = np.array([0.5, 0.5], dtype=np.float64)
    previous_ll = -np.inf
    converged = False
    n_iter = 0

    for n_iter in range(1, max_iter + 1):
        # Compute posterior component probabilities for every sampled pair.
        log_prob = np.stack(
            [
                np.log(weights[component] + eps)
                + np.sum(_log_gaussian_pdf(values, means[component], variances[component], eps=eps), axis=1)
                for component in range(2)
            ],
            axis=1,
        )
        row_max = np.max(log_prob, axis=1, keepdims=True)
        prob = np.exp(log_prob - row_max)
        prob_sum = np.sum(prob, axis=1, keepdims=True) + eps
        responsibilities = prob / prob_sum
        log_likelihood = float(np.sum(row_max + np.log(prob_sum)))

        # Refit component means/variances with the current soft assignments.
        resp_sum = responsibilities.sum(axis=0) + eps
        weights = resp_sum / resp_sum.sum()
        means = (responsibilities[:, :, None] * values[:, None, :]).sum(axis=0) / resp_sum[:, None]
        variances = (
            responsibilities[:, :, None] * ((values[:, None, :] - means) ** 2)
        ).sum(axis=0) / resp_sum[:, None]
        variances = np.maximum(variances, eps)

        if abs(log_likelihood - previous_ll) < 1e-5:
            converged = True
            break
        previous_ll = log_likelihood

    if scalar_input:
        means_out = means.reshape(2)
        variances_out = variances.reshape(2)
    else:
        means_out = means
        variances_out = variances
    positive_component = int(np.argmax(means_out if scalar_input else means.mean(axis=1)))
    return {
        "weights": weights.astype(np.float32),
        "means": means_out.astype(np.float32),
        "variances": variances_out.astype(np.float32),
        "positive_component": positive_component,
        "converged": converged,
        "n_iter": n_iter,
        "model_type": "gmm",
        "metric": "cosine",
    }


def fit_distance_mixture(values, prior_model, max_iter=200, eps=1e-6):
    """Dispatch to the requested mixture family while preserving a shared API."""
    prior_model = prior_model.lower()
    if prior_model == "bmm":
        return fit_cosine_beta_mixture(values, max_iter=max_iter, eps=eps)
    if prior_model == "gmm":
        return fit_gaussian_mixture(values, max_iter=max_iter, eps=eps)
    raise ValueError(f"Unsupported prior_model: {prior_model}")


def print_mixture_fit_result(name, params):
    """Print a compact summary so prior artifacts can be inspected from logs."""
    print(
        f"Prior fit [{name}] model={params.get('model_type')} | "
        f"converged={params.get('converged')} | "
        f"n_iter={params.get('n_iter')} | "
        f"weights={np.asarray(params['weights']).tolist()} | "
        f"means={np.asarray(params['means']).tolist()} | "
        f"variances={np.asarray(params['variances']).tolist()} | "
        f"positive_component={params.get('positive_component')}"
    )


def mixture_positive_distance_responsibility_torch(distance, params, eps=1e-6):
    """
    Convert pairwise prior values into P(positive component | value).

    The returned matrix is later used as a soft attraction weight for pairs that
    look like false negatives under the fitted prior.
    """
    model_type = params.get("model_type", "gmm")
    if model_type == "gmm":
        values = distance
        means = params["means"].to(device=values.device, dtype=values.dtype)
        variances = params["variances"].to(device=values.device, dtype=values.dtype).clamp_min(eps)
        weights = params["weights"].to(device=values.device, dtype=values.dtype)
        positive_component = int(params["positive_component"])

        if means.ndim == 1:
            flat_values = values.reshape(-1, 1)
            output_shape = values.shape
            means = means.reshape(2, 1)
            variances = variances.reshape(2, 1)
        else:
            flat_values = values.reshape(-1, means.shape[-1])
            output_shape = values.shape[:-1]
        log_prob = (
            torch.log(weights + eps)
            - 0.5 * (
                torch.log(2.0 * torch.tensor(math.pi, device=values.device, dtype=values.dtype) * variances)
                + ((flat_values[:, None, :] - means[None, :, :]) ** 2) / variances[None, :, :]
            ).sum(dim=2)
        )
        responsibilities = torch.softmax(log_prob, dim=1)
        return responsibilities[:, positive_component].reshape(output_shape)

    if model_type == "cosine_bmm":
        return mixture_positive_cosine_bmm_responsibility_torch(distance, params, eps=eps)

    raise ValueError(f"Unsupported prior model_type: {model_type}")


def prior_pair_value_matrix(prior_features, params, segment_idx=None, eps=1e-8):
    """
    Build an all-pairs cosine matrix from prior features for the current batch.

    When segment_idx is set, only that temporal segment is compared; otherwise
    the full sample feature sequence is flattened before comparison.
    """
    if segment_idx is None:
        if prior_features.ndim >= 4 and prior_features.shape[-1] == 2:
            features = prior_features.reshape(prior_features.shape[0], -1, 2)
        else:
            features = prior_features.reshape(prior_features.shape[0], -1)
    else:
        features = prior_features[:, segment_idx, :]
    if features.ndim == 3 and features.shape[-1] == 2:
        values = []
        for variable_idx in range(features.shape[-1]):
            variable_features = features[..., variable_idx]
            normalized = torch.nn.functional.normalize(variable_features, dim=1, eps=eps)
            values.append(torch.mm(normalized, normalized.t()))
        return torch.stack(values, dim=-1)

    normalized = torch.nn.functional.normalize(features, dim=1, eps=eps)
    return torch.mm(normalized, normalized.t())


def prior_positive_probability_matrix(prior_features, params, segment_idx=None):
    """Return prior-based positive probabilities for every pair in a batch."""
    prior_values = prior_pair_value_matrix(prior_features, params, segment_idx=segment_idx)
    return mixture_positive_distance_responsibility_torch(prior_values, params)


def gmm_params_to_torch(params):
    """Move NumPy mixture parameters into tensors used during training."""
    torch_params = {
        "weights": torch.tensor(params["weights"], dtype=torch.float32),
        "means": torch.tensor(params["means"], dtype=torch.float32),
        "variances": torch.tensor(params["variances"], dtype=torch.float32),
        "positive_component": int(params.get("positive_component", params.get("high_component", np.argmax(params["means"])))),
        "converged": bool(params.get("converged", False)),
        "n_iter": int(params.get("n_iter", 0)),
        "model_type": params.get("model_type", "gmm"),
    }
    if "alpha" in params:
        torch_params["alpha"] = torch.tensor(params["alpha"], dtype=torch.float32)
    if "beta" in params:
        torch_params["beta"] = torch.tensor(params["beta"], dtype=torch.float32)
    if "high_component" in params:
        torch_params["high_component"] = int(params["high_component"])
    if "metric" in params:
        torch_params["metric"] = params["metric"]
    return torch_params


def compute_adjacent_delta_features(features):
    """Compute first-order temporal changes between neighboring prior segments."""
    delta = np.zeros_like(features)
    delta[:, 1:, :] = features[:, 1:, :] - features[:, :-1, :]
    return delta


def apply_delta_transform(features, prior_delta_mode):
    """Select whether priors use magnitudes, deltas, concatenation, or both."""
    prior_delta_mode = prior_delta_mode.lower()
    if prior_delta_mode == "none":
        return features

    delta = compute_adjacent_delta_features(features)
    if prior_delta_mode == "delta":
        return delta
    if prior_delta_mode == "concat":
        return np.concatenate((features, delta), axis=-1)
    if prior_delta_mode == "both":
        return np.stack((features, delta), axis=-1)
    raise ValueError(f"Unsupported prior_delta_mode: {prior_delta_mode}")


def concatenate_prior_feature_sets(feature_sets):
    """Join modality prior features for directed inter-modal branches."""
    if feature_sets and _is_dual_prior_features(feature_sets[0]):
        return np.concatenate(feature_sets, axis=-2)
    return np.concatenate(feature_sets, axis=-1)


def build_magnitude_prior(
    data,
    dataset_name,
    segment_len=4,
    num_random_pairs=3500,
    seed=0,
    prior_model="gmm",
    prior_delta_mode="none",
    prior_fit_max_iter=200,
):
    """
    Build modality and inter-modal magnitude priors for one training split.

    The output keeps raw prior features plus fitted mixtures. Training uses the
    features to compute batch pair similarities and the mixtures to transform
    those similarities into positive-pair probabilities.
    """
    prior_model = prior_model.lower()
    prior_delta_mode = prior_delta_mode.lower()
    if prior_delta_mode not in ["none", "delta", "concat", "both"]:
        raise ValueError(f"Unsupported prior_delta_mode: {prior_delta_mode}")

    feature_compute_start = time.perf_counter()
    rng = np.random.RandomState(seed)
    modality_features = extract_magnitude_features(
        data,
        dataset_name,
        segment_len=segment_len,
        method="rms",
        log_transform=True,
        normalize_method="none",
    )
    modality_features = [
        _as_float32(apply_delta_transform(features, prior_delta_mode))
        for features in modality_features
    ]
    branch_features = {}
    if len(modality_features) >= 3:
        # Three-modality datasets get directed pair priors for every modality pair.
        inter_specs = [
            (0, 1), (1, 0),
            (0, 2), (2, 0),
            (1, 2), (2, 1),
        ]
        for left_idx, right_idx in inter_specs:
            branch_features[f"pair_mod{left_idx + 1}_mod{right_idx + 1}"] = _as_float32(
                concatenate_prior_feature_sets((modality_features[left_idx], modality_features[right_idx]))
            )

    feature_sets = []
    for mod_idx, features in enumerate(modality_features, start=1):
        feature_sets.extend([
            (f"mod{mod_idx}_sample", features, "sample"),
            (f"mod{mod_idx}_segment", features, "segment"),
        ])
    for branch_name, features in branch_features.items():
        feature_sets.append((f"{branch_name}_sample", features, "sample"))

    feature_compute_time = time.perf_counter() - feature_compute_start
    total_compute_time = feature_compute_time
    total_fit_time = 0.0
    fit_label = prior_model.upper()
    print(f"Prior timing [feature preparation]: compute={feature_compute_time:.3f}s")

    gmm = {}
    for name, features, granularity in feature_sets:
        prior_compute_start = time.perf_counter()
        # Sample similarities at the same granularity that will be queried in training.
        if granularity == "sample":
            prior_values = collect_sample_prior_values(
                features,
                num_random_pairs,
                rng,
            )
        else:
            prior_values = collect_segment_prior_values(
                features,
                num_random_pairs,
                rng,
            )
        prior_compute_time = time.perf_counter() - prior_compute_start

        fit_start = time.perf_counter()
        gmm[name] = fit_distance_mixture(
            prior_values,
            prior_model=prior_model,
            max_iter=prior_fit_max_iter,
        )
        fit_time = time.perf_counter() - fit_start
        total_compute_time += prior_compute_time
        total_fit_time += fit_time

        print_mixture_fit_result(name, gmm[name])
        print(
            f"Prior timing [{name}]: compute={prior_compute_time:.3f}s, "
            f"{fit_label} fit={fit_time:.3f}s, total={prior_compute_time + fit_time:.3f}s"
        )
    print(
        f"Prior timing [total]: compute={total_compute_time:.3f}s, "
        f"{fit_label} fit={total_fit_time:.3f}s, total={total_compute_time + total_fit_time:.3f}s"
    )

    return {
        **{
            f"mod{mod_idx}_features": features
            for mod_idx, features in enumerate(modality_features, start=1)
        },
        **{
            f"{branch_name}_features": features
            for branch_name, features in branch_features.items()
        },
        "gmm": gmm,
    }


def load_or_build_magnitude_prior(
    data,
    dataset_name,
    fold,
    seed,
    segment_len=4,
    num_random_pairs=3500,
    prior_model="gmm",
    prior_delta_mode="none",
    prior_fit_max_iter=200,
):
    """
    Compute magnitude priors for a fold and attach metadata for downstream use.
    """
    prior_model = prior_model.lower()
    prior_delta_mode = prior_delta_mode.lower()
    if prior_delta_mode not in ["none", "delta", "concat", "both"]:
        raise ValueError(f"Unsupported prior_delta_mode: {prior_delta_mode}")

    prior = build_magnitude_prior(
        data,
        dataset_name,
        segment_len=segment_len,
        num_random_pairs=num_random_pairs,
        seed=seed,
        prior_model=prior_model,
        prior_delta_mode=prior_delta_mode,
        prior_fit_max_iter=prior_fit_max_iter,
    )
    if prior_delta_mode == "none":
        prior_feature = "log_rms_magnitude"
    elif prior_delta_mode == "delta":
        prior_feature = "log_rms_delta"
    elif prior_delta_mode == "both":
        prior_feature = "log_rms_magnitude_and_delta_separate"
    else:
        prior_feature = "log_rms_magnitude_delta_concat"
    num_modalities = len([key for key in prior if key.startswith("mod") and key.endswith("_features")])
    feature_shapes = {
        key[:-len("_features")]: list(value.shape)
        for key, value in prior.items()
        if key.endswith("_features")
    }
    metadata = {
        "dataset_name": dataset_name,
        "num_modalities": num_modalities,
        "contrast_mode": "pairwise",
        "fold": fold,
        "seed": seed,
        "segment_len": segment_len,
        "num_random_pairs": num_random_pairs,
        "prior_feature": prior_feature,
        "prior_delta_mode": prior_delta_mode,
        "prior_fit_max_iter": prior_fit_max_iter,
        "normalization": "none",
        "metric": "cosine",
        "prior_model": prior_model,
        "prior_keys": sorted(prior["gmm"].keys()),
        "prior_level": "sample_segment",
        "feature_shapes": feature_shapes,
    }
    prior["metadata"] = metadata
    return prior


def prepare_prior_for_torch(prior):
    """Convert a NumPy prior artifact into tensors keyed by modality/branch name."""
    if prior is None:
        return None
    prior_mixtures = prior.get("gmm", prior.get("bmm", {}))
    return {
        "features": {
            **{
                key[:-len("_features")]: torch.tensor(value, dtype=torch.float32)
                for key, value in prior.items()
                if key.endswith("_features")
            },
        },
        "gmm": {
            name: gmm_params_to_torch(params)
            for name, params in prior_mixtures.items()
        },
        "metadata": prior.get("metadata", {}),
    }


################ BMM alternative is below #######################

def _log_beta_pdf(values, alpha, beta, eps=1e-12):
    """Evaluate a beta density in log space for numerical stability."""
    values = np.clip(values, eps, 1.0 - eps)
    alpha = np.asarray(alpha, dtype=np.float64)
    beta = np.asarray(beta, dtype=np.float64)
    lgamma = np.vectorize(math.lgamma)
    log_norm = lgamma(alpha + beta) - lgamma(alpha) - lgamma(beta)
    return log_norm + (alpha - 1.0) * np.log(values) + (beta - 1.0) * np.log1p(-values)


def _weighted_beta_moments(values, weights, eps=1e-6):
    """Estimate beta parameters from weighted mean/variance during EM updates."""
    weight_sum = np.sum(weights) + eps
    if values.ndim == 1:
        weighted_values = weights * values
        mean = np.sum(weighted_values) / weight_sum
        var = np.sum(weights * (values - mean) ** 2) / weight_sum
    else:
        weighted_values = weights[:, None] * values
        mean = np.sum(weighted_values, axis=0) / weight_sum
        var = np.sum(weights[:, None] * (values - mean) ** 2, axis=0) / weight_sum
    mean = np.clip(mean, eps, 1.0 - eps)
    max_var = mean * (1.0 - mean) - eps
    var = np.clip(var, eps, max_var)
    concentration = mean * (1.0 - mean) / var - 1.0
    alpha = np.maximum(mean * concentration, eps)
    beta = np.maximum((1.0 - mean) * concentration, eps)
    return alpha, beta


def fit_beta_mixture(values, max_iter=200, eps=1e-6):
    """
    Fit a two-component beta mixture with EM.

    The high-mean component is treated as the positive prior component because
    larger cosine values indicate samples or segments that should be closer.
    """
    values = np.clip(np.asarray(values, dtype=np.float64), eps, 1.0 - eps)
    scalar_input = values.ndim == 1
    fit_values = values.reshape(-1, 1) if scalar_input else values.reshape(values.shape[0], -1)
    # Initialize responsibilities by splitting pairs around the median similarity.
    score = fit_values.mean(axis=1)
    median = np.median(score)
    responsibilities = np.stack((score <= median, score > median), axis=1).astype(np.float64)
    responsibilities += eps
    responsibilities /= responsibilities.sum(axis=1, keepdims=True)

    weights = np.array([0.5, 0.5], dtype=np.float64)
    feature_dim = fit_values.shape[1]
    alpha = np.tile(np.array([[2.0], [5.0]], dtype=np.float64), (1, feature_dim))
    beta = np.tile(np.array([[5.0], [2.0]], dtype=np.float64), (1, feature_dim))
    previous_ll = -np.inf
    converged = False
    n_iter = 0

    for n_iter in range(1, max_iter + 1):
        # M-step: update mixture weights and beta parameters from responsibilities.
        weights = responsibilities.mean(axis=0)
        weights = np.clip(weights, eps, 1.0)
        weights /= weights.sum()

        for component in range(2):
            alpha[component], beta[component] = _weighted_beta_moments(
                fit_values,
                responsibilities[:, component],
                eps=eps,
            )

        # E-step: recompute responsibilities under the updated components.
        log_prob = np.stack(
            [
                np.log(weights[component] + eps)
                + np.sum(_log_beta_pdf(fit_values, alpha[component], beta[component], eps=eps), axis=1)
                for component in range(2)
            ],
            axis=1,
        )
        row_max = np.max(log_prob, axis=1, keepdims=True)
        prob = np.exp(log_prob - row_max)
        prob_sum = np.sum(prob, axis=1, keepdims=True) + eps
        responsibilities = prob / prob_sum
        log_likelihood = float(np.sum(row_max + np.log(prob_sum)))
        if abs(log_likelihood - previous_ll) < 1e-5:
            converged = True
            break
        previous_ll = log_likelihood

    means = alpha / (alpha + beta)
    variances = (alpha * beta) / (((alpha + beta) ** 2) * (alpha + beta + 1.0))
    if scalar_input:
        alpha_out = alpha.reshape(2)
        beta_out = beta.reshape(2)
        means_out = means.reshape(2)
        variances_out = variances.reshape(2)
        high_component = int(np.argmax(means_out))
    else:
        alpha_out = alpha
        beta_out = beta
        means_out = means
        variances_out = variances
        high_component = int(np.argmax(means.mean(axis=1)))
    return {
        "alpha": alpha_out.astype(np.float32),
        "beta": beta_out.astype(np.float32),
        "weights": weights.astype(np.float32),
        "means": means_out.astype(np.float32),
        "variances": variances_out.astype(np.float32),
        "high_component": high_component,
        "positive_component": high_component,
        "converged": converged,
        "n_iter": n_iter,
        "model_type": "bmm",
    }


def fit_cosine_beta_mixture(similarities, max_iter=200, eps=1e-6):
    """Fit a beta mixture directly on cosine similarities in the [0, 1] range."""
    similarities = np.asarray(similarities, dtype=np.float64)
    scalar_input = similarities.ndim == 1
    values = similarities.reshape(-1, 1) if scalar_input else similarities.reshape(similarities.shape[0], -1)
    finite_mask = np.all(np.isfinite(values), axis=1)
    values = values[finite_mask]
    if values.size == 0:
        raise ValueError("No finite cosine similarity values were provided for BMM fitting")

    values = np.clip(values, eps, 1.0 - eps)
    fit_values = values.reshape(-1) if scalar_input else values
    params = fit_beta_mixture(fit_values, max_iter=max_iter, eps=eps)
    means = np.asarray(params["means"], dtype=np.float64).reshape(2, -1)
    params["positive_component"] = int(np.argmax(means.mean(axis=1)))
    params["model_type"] = "cosine_bmm"
    params["metric"] = "cosine"
    return params


def mixture_positive_cosine_bmm_responsibility_torch(similarity, params, eps=1e-6):
    """Torch version of beta-mixture responsibilities for cosine prior values."""
    values = torch.clamp(similarity, eps, 1.0 - eps)
    alpha = params["alpha"].to(device=values.device, dtype=values.dtype)
    beta = params["beta"].to(device=values.device, dtype=values.dtype)
    weights = params["weights"].to(device=values.device, dtype=values.dtype)
    positive_component = int(params["positive_component"])

    if alpha.ndim == 1:
        flat_values = values.reshape(-1, 1)
        output_shape = values.shape
        alpha = alpha.reshape(2, 1)
        beta = beta.reshape(2, 1)
    else:
        flat_values = values.reshape(-1, alpha.shape[-1])
        output_shape = values.shape[:-1]
    log_norm = torch.lgamma(alpha + beta) - torch.lgamma(alpha) - torch.lgamma(beta)
    log_prob = (
        torch.log(weights + eps)
        + (
            log_norm[None, :, :]
            + (alpha[None, :, :] - 1.0) * torch.log(flat_values[:, None, :])
            + (beta[None, :, :] - 1.0) * torch.log1p(-flat_values[:, None, :])
        ).sum(dim=2)
    )
    responsibilities = torch.softmax(log_prob, dim=1)
    return responsibilities[:, positive_component].reshape(output_shape)
