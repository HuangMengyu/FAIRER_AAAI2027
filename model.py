import torch
import torch.nn as nn
import torch.nn.functional as F
from models.TC import TC
from models.loss import loss_ntxent
from models.filter_stats import (
    build_fn_analysis_rows,
    fn_analysis_enabled,
    init_fn_analysis_stats,
    save_fn_analysis_outputs,
)
from models.prior_compute import (
    prepare_prior_for_torch,
)

import torch.optim as optim

from tqdm import trange

class base_Model(nn.Module): # encoder
    def __init__(self, input_channels=3, final_out_channels = 128, kernel_size = 25, stride = 3, features_len = 127):
        super(base_Model, self).__init__()

        # Three temporal convolution blocks encode each sensor modality independently.
        self.conv_block1 = nn.Sequential(
            nn.Conv1d(input_channels, 32, kernel_size=kernel_size,
                      stride=stride, bias=False, padding=(kernel_size//2)),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2, padding=1),
            nn.Dropout(0.35)
        )

        self.conv_block2 = nn.Sequential(
            nn.Conv1d(32, 64, kernel_size=8, stride=1, bias=False, padding=4),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2, padding=1)
        )

        self.conv_block3 = nn.Sequential(
            nn.Conv1d(64, final_out_channels, kernel_size=8, stride=1, bias=False, padding=4),
            nn.BatchNorm1d(final_out_channels),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2, padding=1),
        )

    def forward(self, x_in):
        x = self.conv_block1(x_in)
        x = self.conv_block2(x)
        x = self.conv_block3(x)

        return x

class MLP(nn.Module):
    def __init__(self, in_channels, hidden_channels, n_classes, bn = True):
        super(MLP, self).__init__()
        self.in_channels = in_channels
        self.n_classes = n_classes
        self.hidden_channels = hidden_channels
        self.fc1 = nn.Linear(self.in_channels, self.hidden_channels)
        self.fc2 = nn.Linear(self.hidden_channels, self.n_classes)
        self.ac = nn.ReLU()
        self.bn = nn.BatchNorm1d(hidden_channels)

    def forward(self, x):
        hidden = self.fc1(x)
        hidden = self.ac(hidden)
        hidden = self.bn(hidden)
        out = self.fc2(hidden)

        return out

class FAIRER(nn.Module):
    def __init__(self, device,
        EEG_encoder,
        EOG_encoder,
        mod3_encoder=None,
        final_out_channels = 128, 
        timesteps=50, 
        hidden_dim=64,
        batch_size=128,
        num_epochs=10,
        warm_epochs=1,
        lr = 1e-3,
        depth=4,
        filter_temporal=True,
        filter_intra=True,
        filter_inter=True,
        fn_filter_use_binary=True,
        fn_filter_use_prior=True,
        use_prior=False,
        prior_info=None,
        pretrain_labels=None,
        fn_analysis=False,
        fn_analysis_dir=None,
        fn_analysis_context=None,
        ):
        super(FAIRER, self).__init__()
        self.EEG_encoder = EEG_encoder
        self.EOG_encoder = EOG_encoder
        self.mod3_encoder = mod3_encoder
        self.encoders = [self.EEG_encoder, self.EOG_encoder]
        if self.mod3_encoder is not None:
            self.encoders.append(self.mod3_encoder)
        self.EEG_contrasting = TC(device, final_out_channels, timesteps, hidden_dim, depth)
        self.EOG_contrasting = TC(device, final_out_channels, timesteps, hidden_dim, depth)
        self.contrast_modules = [self.EEG_contrasting, self.EOG_contrasting]
        if self.mod3_encoder is not None:
            self.MOD3_contrasting = TC(device, final_out_channels, timesteps, hidden_dim, depth)
            self.contrast_modules.append(self.MOD3_contrasting)
        self.batch_size = batch_size
        self.device = device
        self.num_epochs = int(num_epochs)
        self.warm_epochs = int(warm_epochs)
        self.device = device

        # Projection heads map modality-specific temporal summaries into a shared space.
        def make_shared_projection_head():
            return nn.Sequential(
                nn.Linear(hidden_dim, final_out_channels // 2),
                nn.BatchNorm1d(final_out_channels // 2),
                nn.ReLU(inplace=True),
                nn.Linear(final_out_channels // 2, final_out_channels // 4),
            )

        self.shared_projection_head_1 = make_shared_projection_head()
        self.shared_projection_head_2 = make_shared_projection_head()
        self.shared_projection_heads = [self.shared_projection_head_1, self.shared_projection_head_2]
        if self.mod3_encoder is not None:
            self.shared_projection_head_3 = make_shared_projection_head()
            self.shared_projection_heads.append(self.shared_projection_head_3)

        # Binary classifiers estimate whether candidate pairs are likely false negatives.
        def make_temporal_binary():
            return nn.Sequential(
                nn.Linear(final_out_channels * 2, final_out_channels),
                nn.BatchNorm1d(final_out_channels),
                nn.ReLU(inplace=True),
                nn.Dropout(p=0.1),
                nn.Linear(final_out_channels, 1)
            )

        binary_projection_dim = (final_out_channels // 4) * 2
        def make_sample_binary():
            return nn.Sequential(
                nn.Linear(binary_projection_dim, final_out_channels // 4),
                nn.BatchNorm1d(final_out_channels // 4),
                nn.ReLU(inplace=True),
                nn.Dropout(p=0.1),
                nn.Linear(final_out_channels // 4, 1)
            )

        self.temporal_binary = make_temporal_binary()
        self.intra_binary = make_sample_binary()
        self.inter_binary = make_sample_binary()
        self.temporal_binaries = {"mod1": self.temporal_binary}
        self.intra_binaries = {"mod1": self.intra_binary}
        for mod_idx in range(2, len(self.encoders) + 1):
            temporal_key = f"mod{mod_idx}"
            temporal_module = make_temporal_binary()
            setattr(self, f"temporal_binary_{temporal_key}", temporal_module)
            self.temporal_binaries[temporal_key] = temporal_module

            intra_module = make_sample_binary()
            setattr(self, f"intra_binary_{temporal_key}", intra_module)
            self.intra_binaries[temporal_key] = intra_module

        self.inter_binaries = {}
        # Build one classifier per directed inter-modal contrastive branch when needed.
        inter_specs = self._get_inter_modal_specs()
        if inter_specs:
            if len(self.encoders) <= 2:
                for spec in inter_specs:
                    self.inter_binaries[self._inter_branch_key(spec)] = self.inter_binary
            else:
                first_key = self._inter_branch_key(inter_specs[0])
                self.inter_binaries[first_key] = self.inter_binary
                for spec in inter_specs[1:]:
                    branch_key = self._inter_branch_key(spec)
                    inter_module = make_sample_binary()
                    setattr(self, f"inter_binary_{branch_key}", inter_module)
                    self.inter_binaries[branch_key] = inter_module

        encoder_params = [param for encoder in self.encoders for param in encoder.parameters()]
        contrast_params = [param for module in self.contrast_modules for param in module.parameters()]
        projection_params = [param for module in self.shared_projection_heads for param in module.parameters()]
        # Main optimizer updates encoders, temporal modules, and projection heads.
        self.optimizer = optim.AdamW([{'params':encoder_params},
                                        {'params':contrast_params},
                                        {'params':projection_params}], lr, betas=(0.5, 0.99), weight_decay=3e-4)
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, mode='min', factor=0.9, patience=20)

        binary_modules = list(self.temporal_binaries.values()) + list(self.intra_binaries.values()) + list(self.inter_binaries.values())
        seen_modules = set()
        binary_params = []
        for module in binary_modules:
            if id(module) in seen_modules:
                continue
            seen_modules.add(id(module))
            binary_params.extend(module.parameters())
        # Binary classifiers are trained separately from the contrastive objective.
        self.binary_optimizer = optim.AdamW([{'params': binary_params}], lr, betas=(0.5, 0.99), weight_decay=3e-4)

        self.filter_temporal = filter_temporal
        self.filter_intra = filter_intra
        self.filter_inter = filter_inter
        self.fn_filter_use_binary = fn_filter_use_binary
        self.fn_filter_use_prior = fn_filter_use_prior
        self.use_prior = use_prior and prior_info is not None
        self.prior = prepare_prior_for_torch(prior_info) if self.use_prior else None
        # Labels are stored only for optional final-epoch FAR/precision reporting.
        self.pretrain_labels = torch.tensor(pretrain_labels, dtype=torch.long) if pretrain_labels is not None else None
        self.fn_analysis = bool(fn_analysis)
        self.fn_analysis_dir = fn_analysis_dir
        self.fn_analysis_context = fn_analysis_context or {}
        self.fn_analysis_attraction_rows = []

    def _get_inter_modal_specs(self):
        """List directed modality pairs used for inter-modal contrastive losses."""
        if len(self.encoders) <= 2:
            return [('pair', 0, 1), ('pair', 1, 0)]
        return [
            ('pair', 0, 1), ('pair', 1, 0),
            ('pair', 0, 2), ('pair', 2, 0),
            ('pair', 1, 2), ('pair', 2, 1),
        ]

    def _inter_branch_key(self, spec):
        """Create the key shared by inter-modal prior features and binary heads."""
        return f"pair_mod{spec[1] + 1}_mod{spec[2] + 1}"

    def should_filter_epoch(self, epoch):
        """Delay false-negative filtering until representations have warmed up."""
        return epoch >= self.warm_epochs

    def get_prior_features(self, modality, index):
        """Select prior features for the current batch indices and move them to device."""
        if not self.use_prior or self.prior is None or index is None:
            return None
        if modality not in self.prior["features"]:
            return None
        index = index.detach().cpu().long()
        return self.prior["features"][modality][index].to(self.device)

    def get_prior_gmm(self, key):
        """Return the fitted mixture parameters for a modality or branch key."""
        if not self.use_prior or self.prior is None:
            return None
        return self.prior["gmm"].get(key)

    def get_batch_labels(self, index):
        """Fetch pretraining labels for offline analysis without exposing them to training loss."""
        if self.pretrain_labels is None or index is None:
            return None
        index = index.detach().cpu().long()
        return self.pretrain_labels[index].to(self.device)

    def make_filter_stats(self, epoch, filter_active):
        """Create analysis storage only for the final filtering-active SSL epoch."""
        filter_stats = {}
        if self.fn_analysis and filter_active and epoch == self.num_epochs - 1:
            init_fn_analysis_stats(filter_stats, epoch)
        return filter_stats

    def append_and_save_fn_analysis(self, filter_stats):
        """Persist final-epoch precision/FAR rows once per fold and seed."""
        if not fn_analysis_enabled(filter_stats):
            return
        attraction_rows = build_fn_analysis_rows(
            filter_stats,
            context=self.fn_analysis_context,
        )
        self.fn_analysis_attraction_rows.extend(attraction_rows)
        if self.fn_analysis_dir is not None:
            save_fn_analysis_outputs(
                self.fn_analysis_dir,
                self.fn_analysis_attraction_rows,
            )
            print(f"Saved false-negative attraction analysis to {self.fn_analysis_dir}")

    def forward(self, train_loader):
        lambda_1 = 0.1
        lambda_2 = 0.6
        lambda_3 = 0.4
        pbar = trange(self.num_epochs)
        for e in pbar:
            epoch_losses = []
            epoch_binary_losses = []
            filter_active = self.should_filter_epoch(e)
            filter_stats = self.make_filter_stats(e, filter_active)
            for batch in train_loader:
                # Each SSL batch contains original modalities, augmented modalities, and sample indices.
                *batch_tensors, index = batch
                if index.shape[0] < 2:
                    continue
                batch_tensors = [tensor.to(self.device) for tensor in batch_tensors]
                x = tuple(batch_tensors)

                if filter_active:
                    sum_1, L_C_intra, L_C_TF, L_binary = self.loss_compute(x, index=index, filter_neg=True, filter_stats=filter_stats)
                else:
                    sum_1, L_C_intra, L_C_TF, L_binary = self.loss_compute(x, index=index)

                loss_C_intra = torch.mean(L_C_intra)
                loss_C_TF = torch.mean(L_C_TF)

                # Combine temporal, intra-modal, and inter-modal contrastive losses.
                loss = lambda_1*sum_1 + lambda_2*loss_C_intra + lambda_3*loss_C_TF

                # Update representation-learning modules.
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                epoch_losses.append(float(loss))

                epoch_binary_losses.append(float(L_binary))
                # Update false-negative classifiers with the sampled pair labels.
                self.binary_optimizer.zero_grad()
                L_binary.backward()
                self.binary_optimizer.step()

            self.scheduler.step(e)
            if not epoch_losses:
                continue
            avg_loss = sum(epoch_losses) / len(epoch_losses)
            avg_binary_loss = sum(epoch_binary_losses) / len(epoch_binary_losses)
            pbar.set_description(f"avg_loss: {str(avg_loss)}, avg_binary_loss: {str(avg_binary_loss)}")
            self.append_and_save_fn_analysis(filter_stats)

    def form_binary_loss_data(self, x, x_aug):
        batch_size = x.shape[0]
        x = x.detach().to(self.device)
        x_aug = x_aug.detach().to(self.device)

        x_norm = F.normalize(x.reshape(batch_size, -1), dim=1)
        x_aug_norm = F.normalize(x_aug.reshape(batch_size, -1), dim=1)
        similarity = torch.mm(x_norm, x_aug_norm.t())
        pos_neg_similarity = torch.mm(x_aug_norm, x_aug_norm.t())
        joint_similarity = torch.minimum(similarity, pos_neg_similarity)
        least_similar_idx = torch.argmin(joint_similarity, dim=1)
        random_neg_idx = torch.randint(0, batch_size - 1, (batch_size,), device=self.device)
        anchor_idx = torch.arange(batch_size, device=self.device)
        random_neg_idx = random_neg_idx + (random_neg_idx >= anchor_idx).long()
        positive_scores = similarity[anchor_idx, anchor_idx]
        least_neg_scores = joint_similarity[anchor_idx, least_similar_idx]
        random_neg_scores = joint_similarity[anchor_idx, random_neg_idx]
        random_neg_labels = (
            (random_neg_scores - least_neg_scores)
            / (positive_scores - least_neg_scores).clamp_min(1e-8)
        ).clamp(0.0, 1.0)

        # Train binary heads with positives, least-similar negatives, and soft random negatives.
        pos_pairs = torch.cat((x, x_aug), dim=1)
        least_similar_neg_pairs = torch.cat((x, x_aug[least_similar_idx]), dim=1)
        random_neg_pairs = torch.cat((x, x_aug[random_neg_idx]), dim=1)

        pairs = torch.cat((pos_pairs, least_similar_neg_pairs, random_neg_pairs), dim=0)
        labels = torch.cat((
            torch.ones(batch_size, device=self.device),
            torch.zeros(batch_size, device=self.device),
            random_neg_labels,
        ), dim=0)

        shuffle_idx = torch.randperm(pairs.shape[0], device=self.device)
        return pairs[shuffle_idx], labels[shuffle_idx]

    def loss_compute(self, x, index=None, filter_neg=False, filter_stats=None):
        num_modalities = len(self.encoders)
        # Split the SSL tuple into original views and augmented views per modality.
        modalities = x[:num_modalities]
        augmented_modalities = x[num_modalities: num_modalities * 2]
        if len(modalities) != len(augmented_modalities):
            raise ValueError(
                f"Expected {num_modalities} original and augmented modalities, got {len(x)} tensors"
            )

        # Encode both views before temporal, intra-modal, and inter-modal losses.
        features = [
            F.normalize(encoder(modality), dim=1)
            for encoder, modality in zip(self.encoders, modalities)
        ]
        augmented_features = [
            F.normalize(encoder(modality), dim=1)
            for encoder, modality in zip(self.encoders, augmented_modalities)
        ]

        temporal_filter = filter_neg and self.filter_temporal
        intra_filter = filter_neg and self.filter_intra
        inter_filter = filter_neg and self.filter_inter
        batch_labels = self.get_batch_labels(index)

        # Fetch optional raw-prior features and fitted mixtures for this batch.
        # Sample priors are used for full-sequence losses; segment priors are used for TC.
        priors = [self.get_prior_features(f"mod{i + 1}", index) for i in range(num_modalities)]
        sample_prior_gmms = [self.get_prior_gmm(f"mod{i + 1}_sample") for i in range(num_modalities)]
        segment_prior_gmms = [self.get_prior_gmm(f"mod{i + 1}_segment") for i in range(num_modalities)]
        temporal_prior_is_segment = True

        temporal_losses = []
        temporal_binary_items = []
        projected = []
        projected_aug = []
        # Temporal contrastive losses predict future segments within each modality.
        for mod_idx, (contrast_module, feature, augmented_feature) in enumerate(zip(self.contrast_modules, features, augmented_features)):
            mod_key = f"mod{mod_idx + 1}"
            temporal_binary_classifier = self.temporal_binaries[mod_key]
            temporal_prior_gmm = segment_prior_gmms[mod_idx]
            loss_forward, z, c, pairs, labels = contrast_module(
                feature,
                augmented_feature,
                filter_neg=temporal_filter,
                binary_classifier=temporal_binary_classifier,
                return_binary_data=True,
                fn_filter_use_binary=self.fn_filter_use_binary,
                fn_filter_use_prior=self.fn_filter_use_prior,
                prior_features=priors[mod_idx],
                prior_gmm=temporal_prior_gmm,
                prior_is_segment=temporal_prior_is_segment,
                filter_stats=filter_stats,
                stats_key=f"temporal:mod{mod_idx + 1}",
                labels=batch_labels,
            )
            loss_backward, _, c_aug, pairs_aug, labels_aug = contrast_module(
                augmented_feature,
                feature,
                filter_neg=temporal_filter,
                binary_classifier=temporal_binary_classifier,
                return_binary_data=True,
                fn_filter_use_binary=self.fn_filter_use_binary,
                fn_filter_use_prior=self.fn_filter_use_prior,
                prior_features=priors[mod_idx],
                prior_gmm=temporal_prior_gmm,
                prior_is_segment=temporal_prior_is_segment,
                filter_stats=filter_stats,
                stats_key=f"temporal:mod{mod_idx + 1}",
                labels=batch_labels,
            )
            temporal_losses.extend([loss_forward, loss_backward])
            temporal_binary_items.extend([
                (temporal_binary_classifier, pairs, labels),
                (temporal_binary_classifier, pairs_aug, labels_aug),
            ])
            projected.append((z, c))
            projected_aug.append(c_aug)

        intra_losses = []
        intra_binary_items = []
        # Intra-modal losses contrast full-sequence embeddings across augmentations.
        for mod_idx, ((_, c), c_aug) in enumerate(zip(projected, projected_aug)):
            mod_key = f"mod{mod_idx + 1}"
            intra_binary_classifier = self.intra_binaries[mod_key]
            loss_intra, _ = loss_ntxent(
                [c, c_aug],
                self.device,
                filter_neg=intra_filter,
                binary_classifier=intra_binary_classifier,
                fn_filter_use_binary=self.fn_filter_use_binary,
                fn_filter_use_prior=self.fn_filter_use_prior,
                prior_features=priors[mod_idx],
                prior_gmm=sample_prior_gmms[mod_idx],
                filter_stats=filter_stats,
                stats_key=f"intra:{mod_key}",
                labels=batch_labels,
            )
            intra_losses.append(loss_intra)
            pairs, labels = self.form_binary_loss_data(c, c_aug)
            intra_binary_items.append((intra_binary_classifier, pairs, labels))

        # Shared projections put modality embeddings into a common inter-modal space.
        shared_projected = [
            projection_head(z)
            for projection_head, (z, _) in zip(self.shared_projection_heads, projected)
        ]

        def inter_prior(branch_key, fallback_idx):
            """Use directed branch priors when available, otherwise fall back to modality priors."""
            branch_features = self.get_prior_features(branch_key, index)
            branch_gmm = self.get_prior_gmm(f"{branch_key}_sample")
            if branch_features is not None and branch_gmm is not None:
                return branch_features, branch_gmm
            return priors[fallback_idx], sample_prior_gmms[fallback_idx]

        inter_losses = []
        inter_binary_items = []
        # Inter-modal losses align different sensor modalities from the same sample.
        for spec in self._get_inter_modal_specs():
            left_idx, right_idx = spec[1], spec[2]
            branch_key = self._inter_branch_key(spec)
            inter_binary_classifier = self.inter_binaries[branch_key]
            branch_prior_features, branch_prior_gmm = inter_prior(branch_key, right_idx)
            loss_inter, _ = loss_ntxent(
                [shared_projected[left_idx], shared_projected[right_idx]],
                self.device,
                filter_neg=inter_filter,
                binary_classifier=inter_binary_classifier,
                fn_filter_use_binary=self.fn_filter_use_binary,
                fn_filter_use_prior=self.fn_filter_use_prior,
                prior_features=branch_prior_features,
                prior_gmm=branch_prior_gmm,
                filter_stats=filter_stats,
                stats_key=f"inter:{branch_key}",
                labels=batch_labels,
            )
            inter_losses.append(loss_inter)
            pairs, labels = self.form_binary_loss_data(shared_projected[left_idx], shared_projected[right_idx])
            inter_binary_items.append((inter_binary_classifier, pairs, labels))

        # Supervise all binary false-negative detectors collected above.
        bce_loss = nn.BCEWithLogitsLoss()
        binary_loss_terms = []
        for binary_classifier, pairs, labels in temporal_binary_items:
            temporal_preds = binary_classifier(pairs)
            binary_loss_terms.append(bce_loss(temporal_preds.squeeze(), labels))
        for binary_classifier, pairs, labels in intra_binary_items:
            intra_preds = binary_classifier(pairs)
            binary_loss_terms.append(bce_loss(intra_preds.squeeze(), labels))
        for binary_classifier, pairs, labels in inter_binary_items:
            inter_preds = binary_classifier(pairs)
            binary_loss_terms.append(bce_loss(inter_preds.squeeze(), labels))
        L_binary = sum(binary_loss_terms) if binary_loss_terms else features[0].new_zeros(())

        sum_1 = sum(temporal_losses)
        L_C_intra = sum(intra_losses) / len(intra_losses)
        L_C_TF = sum(inter_losses) / len(inter_losses)

        return sum_1, L_C_intra, L_C_TF, L_binary

        



class Model(nn.Module):
    def __init__(self, 
        mod1_dims=2,
        mod2_dims=1,
        mod3_dims=None,
        output_dims=127,
        device='cuda',
        num_class=5,
        final_out_channels = 128, 
        kernel_size = 25, 
        stride = 3, 
        timesteps=50, 
        hidden_dim=64, 
        batch_size=128,
        num_epochs=10,
        warm_epochs=1,
        lr = 1e-3,
        depth=4,
        filter_temporal=True,
        filter_intra=True,
        filter_inter=True,
        fn_filter_use_binary=True,
        fn_filter_use_prior=True,
        use_prior=False,
        prior_info=None,
        pretrain_labels=None,
        fn_analysis=False,
        fn_analysis_dir=None,
        fn_analysis_context=None,
        ):
        super(Model, self).__init__()
  
        # Instantiate one temporal encoder per modality and wrap them in FAIRER pretraining.
        self.EEG_encoder = base_Model(mod1_dims, final_out_channels, kernel_size, stride, output_dims)
        self.EOG_encoder = base_Model(mod2_dims, final_out_channels, kernel_size, stride, output_dims)
        self.MOD3_encoder = base_Model(mod3_dims, final_out_channels, kernel_size, stride, output_dims) if mod3_dims is not None else None
        self.num_modalities = 3 if mod3_dims is not None else 2
        
        self.FAIRER = FAIRER(device,
            EEG_encoder = self.EEG_encoder,
            EOG_encoder = self.EOG_encoder, 
            mod3_encoder = self.MOD3_encoder,
            final_out_channels = final_out_channels, 
            timesteps=timesteps, 
            hidden_dim=hidden_dim,
            batch_size=batch_size,
            num_epochs=num_epochs,
            warm_epochs=warm_epochs,
            lr = lr,
            depth=depth,
            filter_temporal=filter_temporal,
            filter_intra=filter_intra,
            filter_inter=filter_inter,
            fn_filter_use_binary=fn_filter_use_binary,
            fn_filter_use_prior=fn_filter_use_prior,
            use_prior=use_prior,
            prior_info=prior_info,
            pretrain_labels=pretrain_labels,
            fn_analysis=fn_analysis,
            fn_analysis_dir=fn_analysis_dir,
            fn_analysis_context=fn_analysis_context,
        )
        
        self.classifier = MLP(hidden_dim * self.num_modalities, hidden_dim, num_class)

    def forward(self, x, ssl = False):
        if ssl == False: # input will be a single sample
            # Supervised path: encode modalities, summarize with transformers, and classify.
            encoder_list = [self.EEG_encoder, self.EOG_encoder]
            if self.MOD3_encoder is not None:
                encoder_list.append(self.MOD3_encoder)
            modality_features = [encoder(modality) for encoder, modality in zip(encoder_list, x)]
            transformer_features = [
                contrast_module.seq_transformer(modality_feature.transpose(1,2)).reshape(modality_feature.shape[0], -1)
                for contrast_module, modality_feature in zip(self.FAIRER.contrast_modules, modality_features)
            ]
            features_flat = torch.cat(transformer_features, dim=1)
        
            return self.classifier(features_flat)
        # SSL path: delegate an entire dataloader to the FAIRER training loop.
        return self.FAIRER(x) #input will be a dataloader
