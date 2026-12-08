import argparse
import random
import sys
from datetime import datetime
import os
import numpy as np
from tqdm import trange
from sklearn.metrics import roc_auc_score, f1_score, balanced_accuracy_score

from model import Model as fairer_model
from common_utils.dataset_loader import get_path_loader_new, get_loader
from base_models import SSLDataSet, FTDataSet
from models.prior_compute import load_or_build_magnitude_prior

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader


DATASET_SUBDIRS = {
    'SleepEDFx': 'SleepEDFx',
    'SleepEDFx_3': 'SleepEDFx_3',
    'PAMAP2': 'PAMAP2',
    'PAMAP2_3': 'PAMAP2_3',
    'UCI-HAR': 'UCI-HAR',
}


def resolve_dataset_path(dataset_name, data_root):
    return os.path.join(data_root, DATASET_SUBDIRS[dataset_name])

def self_supervised_learning(dataset_name, fold, model, X, batch_size, device, model_save_path):
    start_datetime = datetime.now()

    model.to(device)
    model.train()

    dataset = SSLDataSet(X, dataset_name=dataset_name)
    print('SSL dataset:', len(dataset))

    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=16, pin_memory=True, drop_last=False)

    model(dataloader, ssl=True)

    torch.save(model.state_dict(), os.path.join(model_save_path, f'Pretrained_Model_{fold}.pkl'))
    end_datetime = datetime.now()
    time_diff = end_datetime - start_datetime
    time_diff_seconds = time_diff.total_seconds()
    print(f"Pretraining Time for fold {fold}: {time_diff_seconds} seconds")
    

def finetuning(fold, model, train_set, valid_set, n_epoch, lr, batch_size, device, model_save_path, n_classes=5):
    start_datetime = datetime.now()
    model.train()
    model.to(device)
    
    print("Fine-tuning train set:", len(train_set))
    print("Fine-tuning valid set:", len(valid_set))

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=8, pin_memory=True)
    
    loss_func = nn.CrossEntropyLoss()
    
    best_auc = 0
    step = 0

    min_lr = 1e-8

    optimizer = optim.AdamW(model.parameters(), lr, betas=(0.5, 0.99), weight_decay=3e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, mode = 'max', factor=0.8, min_lr=min_lr)
    pbar = trange(n_epoch)
    for _ in pbar:
        for batch_idx, batch in enumerate(train_loader):
            step += 1
            *modalities, y = tuple(t.to(device) for t in batch)
            if y.shape[0] == 1:
                continue  # skip the batch if only one sample
            x = tuple(modalities)
            pred = model(x)
            loss = loss_func(pred, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            gap = max(1, len(train_loader) // 5)
            if step % gap == 0 :
                valid_auc, _ = val(model, valid_set, batch_size, n_classes=n_classes)
                pbar.set_description('Best Validation AUC: {:.4f} --------- AUC on this step: {:.4f}'.format(best_auc, valid_auc))
                if valid_auc > best_auc:
                    best_auc = valid_auc
                    full_state = model.state_dict()
                    torch.save(full_state, os.path.join(model_save_path, f'Finetuned_Model_{fold}.pkl'))
                    scheduler.step(best_auc)
                
    end_datetime = datetime.now()
    time_diff = end_datetime - start_datetime
    time_diff_seconds = time_diff.total_seconds()
    print(f"Finetune Time for fold {fold}: {time_diff_seconds} seconds")
    

def multiclass_auc_with_all_classes(y_true, y_score, n_classes=8):
    y_score = np.array(y_score)
    
    aucs = []
    for c in range(n_classes):
        if np.any(y_true == c):  # class present
            auc = roc_auc_score((y_true == c).astype(int), y_score[:, c])
        else:  # class missing
            auc = np.nan
        aucs.append(auc)
    return aucs, np.nanmean(aucs)  # mean across all classes

def test(model, dataset, batch_size):
    print("Start testing...")
    model.to(device)
    model.eval()
    testloader = DataLoader(dataset, batch_size=batch_size)

    pred_prob = []
    # label = []
    with torch.no_grad():
        for batch in testloader:
            *modalities, y = tuple(t.to(device) for t in batch)
            x = tuple(modalities)
            pred = model(x)
            pred = F.softmax(pred, dim=1)
            pred_prob.extend([i.cpu().detach().numpy().tolist() for i in pred])

    pred_prob = np.array(pred_prob)

    pred_label = np.argmax(pred_prob, axis=1)
    
    F1 = f1_score(dataset.label, pred_label, average='macro', )
    acc = balanced_accuracy_score(dataset.label, pred_label, )
    
    print('F1 is', F1)
    print('acc is', acc)
    model.train()
    return F1, acc, dataset.label

def val(model, dataset, batch_size, n_classes = 5):
    model.to(device)
    model.eval()
    testloader = DataLoader(dataset, batch_size=batch_size)

    pred_prob = []
    with torch.no_grad():
        for batch in testloader:
            *modalities, y = tuple(t.to(device) for t in batch)
            x = tuple(modalities)
            pred = model(x)
            pred = F.softmax(pred, dim=1)
            pred_prob.extend([i.cpu().detach().numpy().tolist() for i in pred])

    pred_prob = np.array(pred_prob)

    _, auc = multiclass_auc_with_all_classes(dataset.label, pred_prob, n_classes= n_classes)
    
    model.train()
    return auc, dataset.label

def str2bool(v):
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Unsupported value encountered.')

def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)  # Numpy module.
    random.seed(seed)  # Python random module.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True




if __name__ == '__main__':
    # Parse experiment, dataset, FAIRER filtering, and raw-prior options.
    parser = argparse.ArgumentParser()
    parser.add_argument("--ssl", type=str2bool, default=True)
    parser.add_argument("--dataset_name", type=str, default='SleepEDFx', choices=['SleepEDFx', 'SleepEDFx_3', 'PAMAP2', 'PAMAP2_3', 'UCI-HAR'])
    parser.add_argument("--data_root", type=str, default=os.environ.get("DATA_ROOT", "data"), help='root directory containing preprocessed dataset folders')
    parser.add_argument("--dataset_path", type=str, default=None, help='optional explicit path to the selected preprocessed dataset')
    parser.add_argument("--model_save_path", type=str, default='.')
    parser.add_argument("--current_num_fold", type=int, default=1) # for running all folds parallelly
    parser.add_argument("--seeds", nargs='*', type=int, default=[0, 20, 40])
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--warm_epochs", "--warm_epoch", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-3)

    parser.add_argument('--final_out_channels', type=int, default=128)
    parser.add_argument('--output_dims', type=int, default=127)
    parser.add_argument('--valid_ratio', type=float, default=0.2, help='validation ratio for splitting training and validation sets.')
    parser.add_argument('--filter_temporal', type=str2bool, default=True, help='whether to apply binary-guided filtering in temporal contrastive losses')
    parser.add_argument('--filter_intra', type=str2bool, default=True, help='whether to apply binary-guided filtering in intra-modal contrastive losses')
    parser.add_argument('--filter_inter', type=str2bool, default=True, help='whether to apply binary-guided filtering in inter-modal contrastive losses')
    parser.add_argument('--fn_filter_use_binary', type=str2bool, default=True, help='whether binary/GMM scores are used for false-negative attraction')
    parser.add_argument('--fn_filter_use_prior', type=str2bool, default=True, help='whether magnitude-prior probabilities are used for false-negative attraction when a prior is available')
    parser.add_argument('--fn_analysis', type=str2bool, default=False, help='whether to save final-epoch false-negative attraction analysis during SSL pretraining')
    parser.add_argument('--fn_analysis_dir', type=str, default=None, help='optional root directory for final-epoch false-negative attraction analysis outputs')
    parser.add_argument('--use_prior', type=str2bool, default=True, help='whether to use log-RMS magnitude cosine-prior mixture filtering')
    parser.add_argument('--prior_fit_only', type=str2bool, default=False, help='fit the prior once, print all prior timing results, and exit successfully before model training; implies --use_prior True')
    parser.add_argument('--prior_model', type=str, default='gmm', choices=['gmm', 'bmm'], help='mixture model for cosine-prior similarities')
    parser.add_argument('--prior_delta_mode', type=str, default='concat', choices=['none', 'delta', 'concat', 'both'], help='whether to use magnitude only, delta only, concatenated magnitude+delta, or separate magnitude/delta pair variables')
    parser.add_argument('--prior_fit_max_iter', type=int, default=200, help='maximum EM iterations for GMM/BMM prior fitting')
    parser.add_argument('--prior_num_random_pairs', type=int, default=4000, help='number of random pairs used to fit the prior mixture model')
    parser.add_argument('--prior_segment_len', type=int, default=4, help='raw segment length used for RMS magnitude prior extraction')
    
    opt = parser.parse_args()
    
    # Prior-fit-only mode reuses the data split path but exits before training.
    if opt.prior_fit_only:
        opt.use_prior = True
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    root_save_path = opt.model_save_path


    print("final_out_channels", opt.final_out_channels)
    print("output_dims", opt.output_dims)

    if not os.path.exists(root_save_path):
        os.makedirs(root_save_path, exist_ok=True)

    n_epoch = opt.epochs
    warm_epoch = opt.warm_epochs
    n_epoch_ft = 10
    lr = opt.lr

    batch_size = opt.batch_size
    batch_size_ssl = batch_size
    
    print("Batch size for pretraining:", batch_size_ssl)
    print("Batch size for finetuning:", batch_size)


    print("n_epoch: ", n_epoch)
    print("warm_epoch: ", warm_epoch)
    print("n_epoch_ft: ", n_epoch_ft)
    print('lr', lr)
    print("batch_size", batch_size)
    print("filter_temporal:", opt.filter_temporal)
    print("filter_intra:", opt.filter_intra)
    print("filter_inter:", opt.filter_inter)
    print("fn_filter_use_binary:", opt.fn_filter_use_binary)
    print("fn_filter_use_prior:", opt.fn_filter_use_prior)
    print("fn_analysis:", opt.fn_analysis)
    print("fn_analysis_dir:", opt.fn_analysis_dir)
    print("use_prior:", opt.use_prior)
    print("prior_fit_only:", opt.prior_fit_only)
    print("prior_model:", opt.prior_model)
    print("prior_delta_mode:", opt.prior_delta_mode)
    print("prior_fit_max_iter:", opt.prior_fit_max_iter)
    print("prior_num_random_pairs:", opt.prior_num_random_pairs)
    print("prior_segment_len:", opt.prior_segment_len)
    print("data_root:", opt.data_root)
    print("dataset_path override:", opt.dataset_path)

    seeds = opt.seeds
    print(seeds)

    ssl = opt.ssl
    if not ssl:
        print("Only Finetuning!")
    
    file_parser = dict()

    # Resolve dataset-specific channel counts, class counts, and sequence length.
    dataset_name = opt.dataset_name
    loader_dataset_name = dataset_name.replace('_3', '')
    mod3_dims = None
    dataset_path = opt.dataset_path or resolve_dataset_path(dataset_name, opt.data_root)
    if loader_dataset_name == 'SleepEDFx':
        if dataset_name == 'SleepEDFx_3':
            print("Using 3-modality input for SleepEDFx, which includes EEG, EOG and EMG.")
            mod1_dims, mod2_dims, mod3_dims = 2, 1, 1
        else:
            mod1_dims, mod2_dims = 2, 1
        n_classes = 5
        time_steps = 50
        print("n_classes:", n_classes, "input_dims", [dim for dim in [mod1_dims, mod2_dims, mod3_dims] if dim is not None], "time_steps", time_steps)
    elif loader_dataset_name == 'PAMAP2':
        if dataset_name == 'PAMAP2_3':
            print("Using 3-modality input for PAMAP2, which includes IMU on hand, IMU on chest and IMU on ankle.")
            mod1_dims, mod2_dims, mod3_dims = 9, 9, 9
        else:
            mod1_dims, mod2_dims = 9, 9
        n_classes = 9
        time_steps = 5 #1
        print("n_classes:", n_classes, "input_dims", [dim for dim in [mod1_dims, mod2_dims, mod3_dims] if dim is not None], "time_steps", time_steps)
    elif loader_dataset_name == 'UCI-HAR':
        n_classes = 6
        mod1_dims = 3
        mod2_dims = 3
        time_steps = 3 #1
        print("n_classes:", n_classes, "input_dims", mod1_dims, mod2_dims, "time_steps", time_steps)
    
    print("Dataset path:", dataset_path)

    file_parser["filepath"] = dataset_path
    file_parser["Fold"] = opt.current_num_fold
    print("Current Fold: ", file_parser["Fold"])

    # Repeat the selected fold for each seed and keep seed-specific checkpoints.
    for seed in seeds:
        print(f'=================Current Seed: {seed}=================')
        set_seed(seed)
        model_save_path = os.path.join(root_save_path, str(seed))
        if not os.path.exists(model_save_path):
            os.makedirs(model_save_path, exist_ok=True)

        i = opt.current_num_fold
        fn_analysis_dir = None
        if opt.fn_analysis:
            # Keep offline label-based analysis separate from checkpoints unless explicitly redirected.
            fn_analysis_root = opt.fn_analysis_dir or os.path.join(model_save_path, "fn_analysis")
            fn_analysis_dir = os.path.join(fn_analysis_root, dataset_name, f"fold_{i}", f"seed_{seed}")


        # Build subject-to-file mappings for the requested preprocessed dataset.
        path, path_name = get_path_loader_new(file_parser["filepath"], dataset_name=dataset_name)


        pretrain_test_F1 = []
        pretrain_test_acc = []
        finetune_test_F1 = []
        finetune_test_acc = []
        
        # Load subject-wise data and split it into SSL pretrain, finetune, validation, and test sets.
        pretrain_data, pretrain_label, finetune_train_data, finetune_train_label, finetune_val_data, finetune_val_label, test_data, test_label = get_loader(file_parser, path, path_name, dataset_name, valid_ratio=opt.valid_ratio)
        prior_info = None
        if opt.use_prior:
            # Fit the raw-signal magnitude prior used to identify likely false negatives.
            prior_info = load_or_build_magnitude_prior(
                pretrain_data,
                dataset_name,
                fold=i,
                seed=seed,
                segment_len=opt.prior_segment_len,
                num_random_pairs=opt.prior_num_random_pairs,
                prior_model=opt.prior_model,
                prior_delta_mode=opt.prior_delta_mode,
                prior_fit_max_iter=opt.prior_fit_max_iter,
            )
            if opt.prior_fit_only:
                print("Prior-fit-only mode complete; exiting before model initialization and training.")
                sys.exit(0)
            
        # Initialize the multi-modal encoder, temporal contrastive modules, and classifier head.
        print("n_classes:", n_classes, "input_dims", [dim for dim in [mod1_dims, mod2_dims, mod3_dims] if dim is not None])
        model = fairer_model(
            mod1_dims=mod1_dims,
            mod2_dims=mod2_dims,
            mod3_dims=mod3_dims,
            output_dims=opt.output_dims,
            device=device,
            num_class=n_classes,
            final_out_channels = opt.final_out_channels, 
            kernel_size = 25, 
            stride = 3, 
            timesteps=time_steps, 
            hidden_dim=64,
            batch_size=batch_size,
            num_epochs=n_epoch,
            warm_epochs=warm_epoch,
            lr = lr,
            depth=4,
            filter_temporal=opt.filter_temporal,
            filter_intra=opt.filter_intra,
            filter_inter=opt.filter_inter,
            fn_filter_use_binary=opt.fn_filter_use_binary,
            fn_filter_use_prior=opt.fn_filter_use_prior,
            use_prior=opt.use_prior,
            prior_info=prior_info,
            pretrain_labels=pretrain_label,
            fn_analysis=opt.fn_analysis,
            fn_analysis_dir=fn_analysis_dir,
            fn_analysis_context={
                "dataset_name": dataset_name,
                "fold": i,
                "seed": seed,
            },
        )
        
        if ssl:
            # Run self-supervised FAIRER pretraining and save the fold checkpoint.
            self_supervised_learning(dataset_name, i, model, pretrain_data, batch_size_ssl, device, model_save_path)

        pretrained_weights = os.path.join(model_save_path, f'Pretrained_Model_{i}.pkl')
        model.load_state_dict(torch.load(pretrained_weights))
        
        # Evaluate the pretrained representation before supervised finetuning.
        model.eval()
        TestSet = FTDataSet(test_data, test_label, dataset_name)
        F1, acc, _ = test(model, TestSet, batch_size=100)
        pretrain_test_F1.append(F1)
        pretrain_test_acc.append(acc)
        
        model.train()

        # Finetune the classifier on the fold's labeled training subset.
        TrainSet = FTDataSet(finetune_train_data, finetune_train_label, dataset_name)
        ValidSet = FTDataSet(finetune_val_data, finetune_val_label, dataset_name)
        finetuning(i, model, TrainSet, ValidSet, n_epoch_ft, lr, batch_size, device, model_save_path, n_classes=n_classes)
        
        # Load the best finetuned checkpoint and report held-out test metrics.
        finetune_weights = torch.load(os.path.join(model_save_path, f'Finetuned_Model_{i}.pkl'), map_location=device)
        model.load_state_dict(finetune_weights, strict=False)
        
        model.eval()
        F11, acc1, _ = test(model, TestSet, batch_size=100)
        finetune_test_F1.append(F11)
        finetune_test_acc.append(acc1)
        

        # print out the 10 fold results
        
        print(f"=================Fold {i} Seed {seed} Results=================")
        print(f"Pretraining Test F1: {pretrain_test_F1}, Acc: {pretrain_test_acc}")
        print(f"Finetuning Test F1: {finetune_test_F1}, Acc: {finetune_test_acc}")
        print(f"===================================================")

        
