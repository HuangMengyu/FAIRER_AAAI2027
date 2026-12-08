import numpy as np

# pretrain data construct is usually (size, channel, seq_len)

def channel_separation(time, dataset_name='SleepEDFx'):
    """Split raw multichannel windows into the modalities expected by each dataset."""
    if dataset_name == 'SleepEDFx':
        EEG_channels = time[:, :-1, :]
        EOG_channel = time[:, -1:, :]
        return EEG_channels, EOG_channel
    elif dataset_name == 'SleepEDFx_3':
        mod1 = time[:, :2, :]
        mod2 = time[:, 2:3, :]
        mod3 = time[:, 3:4, :]
        return mod1, mod2, mod3
    elif dataset_name == 'PAMAP2':
        acc_channels = time[:, :-9, :]
        gyro_channels = time[:, -9:, :]
        return acc_channels, gyro_channels
    elif dataset_name == 'PAMAP2_3':
        mod1 = time[:, :9, :]
        mod2 = time[:, 9:18, :]
        mod3 = time[:, 18:27, :]
        return mod1, mod2, mod3
    elif dataset_name == 'UCI-HAR':
        acc_channels = time[:, :-3, :]
        gyro_channels = time[:, -3:, :]
        return acc_channels, gyro_channels
    else:
        raise ValueError(f"Unsupported dataset_name: {dataset_name}")

def _segment_modality(data, segment_len):
    """Trim each sequence to full segments and reshape to segment windows."""
    sample_size, seq_len, channels = data.shape
    seg_num = seq_len // segment_len
    if seg_num == 0:
        raise ValueError(
            f"segment_len={segment_len} is longer than sequence length={seq_len}"
        )

    valid_len = seg_num * segment_len
    data = data[:, :valid_len, :]
    return np.reshape(data, (sample_size, seg_num, segment_len, channels))

def _normalize(data, axis=-1, eps=1e-8, method="zscore"):
    """Apply the normalization used before prior similarity comparisons."""
    if method == "zscore":
        mean = np.mean(data, axis=axis, keepdims=True)
        std = np.std(data, axis=axis, keepdims=True)
        return (data - mean) / (std + eps)
    elif method == "l2":
        norm = np.linalg.norm(data, axis=axis, keepdims=True)
        return data / (norm + eps)
    elif method is None or method == "none":
        return data
    else:
        raise ValueError(f"Unsupported normalization method: {method}")

def _feature_normalize_axis(normalize_axis):
    """Map named prior-feature normalization axes to NumPy axes."""
    if normalize_axis == "channel":
        return -1
    elif normalize_axis == "segment":
        return 1
    else:
        raise ValueError(f"Unsupported normalize_axis: {normalize_axis}")

def compute_segment_magnitude(data, method="rms", axis=-2):
    """
    Compute one magnitude feature per segment and channel.

    Expected input shape is (..., segment_len, channels), so the default output
    shape is (..., channels).
    """
    data = np.asarray(data)
    if method == "rms":
        return np.sqrt(np.mean(data ** 2, axis=axis))
    elif method == "l2":
        return np.sqrt(np.sum(data ** 2, axis=axis))
    elif method == "mean_abs":
        return np.mean(np.abs(data), axis=axis)
    else:
        raise ValueError(f"Unsupported magnitude method: {method}")

def transform_magnitude_features(
    magnitude,
    eps=1e-8,
    log_transform=True,
    normalize_method="zscore",
    normalize_axis="channel",
):
    """
    Convert segment magnitudes to contrastive-prior features.

    Input and output shape:
        (batch_size, seq_num, channels)
    """
    features = np.asarray(magnitude)
    if features.ndim != 3:
        raise ValueError(
            "magnitude should have shape (batch_size, seq_num, channels)"
        )

    if log_transform:
        features = np.log(features + eps)
    return _normalize(
        features,
        axis=_feature_normalize_axis(normalize_axis),
        eps=eps,
        method=normalize_method,
    )

def extract_magnitude_priors(data, dataset_name, segment_len=4, method="rms"):
    """Extract per-segment magnitude priors for each modality."""
    modality_data = channel_separation(data, dataset_name)

    # Prior code works on (batch, seq_len, channel), while dataloaders use channels first.
    modality_data = [np.transpose(data, (0, 2, 1)) for data in modality_data]

    # Each segment becomes one magnitude vector per sample and modality.
    modality_data = [_segment_modality(data, segment_len) for data in modality_data]

    modality_magnitude = [
        compute_segment_magnitude(data, method=method)
        for data in modality_data
    ]

    return tuple(modality_magnitude)

def extract_magnitude_features(
    data,
    dataset_name,
    segment_len=4,
    method="rms",
    eps=1e-8,
    log_transform=True,
    normalize_method="zscore",
    normalize_axis="channel",
):
    """Build log-magnitude features used by the fitted contrastive priors."""
    modality_magnitude = extract_magnitude_priors(
        data,
        dataset_name,
        segment_len=segment_len,
        method=method,
    )
    modality_features = [
        transform_magnitude_features(
            magnitude,
            eps=eps,
            log_transform=log_transform,
            normalize_method=normalize_method,
            normalize_axis=normalize_axis,
        )
        for magnitude in modality_magnitude
    ]

    return tuple(modality_features)
