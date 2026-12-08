import torch
import torch.nn as nn
import torch.nn.functional as F

from .prior_compute import prior_positive_probability_matrix
from .filter_stats import update_fn_analysis_stats


def weighted_logsumexp(logits, weights, dim=1, eps=1e-12):
    """Log-sum-exp with zero weights treated as excluded entries."""
    weights = torch.clamp(weights, min=0.0)
    neg_inf = torch.full_like(weights, -torch.inf)
    log_weights = torch.where(weights > 0, torch.log(weights.clamp_min(eps)), neg_inf)
    return torch.logsumexp(logits + log_weights, dim=dim)


class InfoNCE(nn.Module):
    def __init__(self, temperature, device, filter=False, binary_classifier=None, prior_features=None, prior_gmm=None, fn_filter_use_binary=True, fn_filter_use_prior=True, filter_stats=None, stats_key=None, labels=None):
        super(InfoNCE, self).__init__()
        self.device = device
        self.temperature = temperature
        self.filter = filter
        self.binary_classifier = binary_classifier
        self.prior_features = prior_features
        self.prior_gmm = prior_gmm
        self.fn_filter_use_binary = fn_filter_use_binary
        self.fn_filter_use_prior = fn_filter_use_prior
        # Offline analysis uses labels only for final-epoch reporting, never for loss construction.
        self.filter_stats = filter_stats
        self.stats_key = stats_key
        self.labels = labels
        self.tau = temperature # scaling factor for masks


    def forward(self, out_1, out_2):
        """
            assume out_1 and out_2 are normalized
            out_1: [batch_size, dim]
            out_2: [batch_size, dim]
        """
        # gather representations in case of distributed training
        bsz = out_1.shape[0]

        raw_out_1 = out_1
        raw_out_2 = out_2
        out_1 = F.normalize(out_1, dim=1)
        out_2 = F.normalize(out_2, dim=1)

        # Positive pairs are aligned by row; all cross-pairs form the denominator.
        pos_sim = torch.sum(out_1 * out_2, dim=-1)
        neg_sim = torch.mm(out_1, out_2.t())

        use_binary_signal = self.fn_filter_use_binary and self.binary_classifier is not None
        use_prior_signal = (
            self.fn_filter_use_prior
            and self.prior_features is not None
            and self.prior_gmm is not None
        )

        if self.filter and (use_binary_signal or use_prior_signal):
            # Reweight likely false negatives so they contribute to the positive mass.
            diag_mask = torch.eye(bsz, dtype=torch.bool, device=self.device)
            neg_mask = ~diag_mask

            binary_output = None
            if use_binary_signal:
                with torch.no_grad():
                    binary_input = torch.cat((
                        raw_out_1.unsqueeze(1).expand(-1, bsz, -1).reshape(-1, raw_out_1.shape[1]),
                        raw_out_2.unsqueeze(0).expand(bsz, -1, -1).reshape(-1, raw_out_2.shape[1]),
                    ), dim=1)
                    binary_output = torch.sigmoid(self.binary_classifier(binary_input)).reshape(bsz, bsz)

            neg_weight = neg_mask.float()

            if use_prior_signal:
                # Prior probabilities come from raw magnitude features, not learned embeddings.
                prior_prob = prior_positive_probability_matrix(self.prior_features, self.prior_gmm)
                prior_decision = prior_prob > 0.5
                attract_weight = prior_prob
            else:
                prior_prob = None
                attract_weight = binary_output

            if use_binary_signal and use_prior_signal:
                # When both filters are enabled, the prior confirms binary-head candidates.
                candidate_mask = neg_mask & (binary_output > 0.5)
                attract_mask = candidate_mask & prior_decision
            elif use_binary_signal:
                attract_mask = neg_mask & (binary_output > 0.5)
            else:
                attract_mask = neg_mask & prior_decision

            neg_weight = neg_weight.masked_fill(attract_mask, 0.0)
            update_fn_analysis_stats(
                self.filter_stats,
                self.stats_key,
                self.labels,
                diag_mask,
                binary_output=binary_output,
                prior_prob=prior_prob,
            )

            scaled_sim = neg_sim / self.temperature
            pos_weight = diag_mask.float() + attract_mask.float() * attract_weight
            denom_weight = pos_weight + neg_weight
            log_pos = weighted_logsumexp(scaled_sim, pos_weight, dim=1)
            log_den = weighted_logsumexp(scaled_sim, denom_weight, dim=1)
            logits = log_den - log_pos
        else:
            scaled_sim = neg_sim / self.temperature
            logits = torch.logsumexp(scaled_sim, dim=1) - torch.diag(scaled_sim)

        logits_re = logits
        pos_loss = torch.mean(logits_re, dim=0)

        return pos_loss, pos_sim

def loss_ntxent(features, device, filter_neg=False, binary_classifier=None, prior_features=None, prior_gmm=None, fn_filter_use_binary=True, fn_filter_use_prior=True, filter_stats=None, stats_key=None, labels=None):
    # Wrap InfoNCE construction so callers can pass modality-specific filters.
    fn = InfoNCE(
        temperature=0.2,
        device=device,
        filter=filter_neg,
        binary_classifier=binary_classifier,
        prior_features=prior_features,
        prior_gmm=prior_gmm,
        fn_filter_use_binary=fn_filter_use_binary,
        fn_filter_use_prior=fn_filter_use_prior,
        filter_stats=filter_stats,
        stats_key=stats_key,
        labels=labels,
    )
    pos_loss, pos_sim = fn(features[0], features[1])
    return pos_loss, pos_sim
