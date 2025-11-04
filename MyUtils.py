import numpy as np
def normalize(ori_data, flag='01'):
    ori_data =  ori_data.T
    data = ori_data.copy()
    if len(data.shape) > 1:   # 2-D
        N , K = data.shape
        minV = np.zeros(shape=K)
        maxV = np.zeros(shape=K)
        for i in range(N):
            minV[i] = np.min(data[i, :])
            maxV[i] = np.max(data[i, :])
            if np.abs(maxV[i] - minV[i]) > 0.00001:
                if flag == '01':   # normalize to [0, 1]
                    data[i, :] = (data[i, :] - minV[i]) / (maxV[i] - minV[i])
                else:
                    data[i, :] = 2 * (data[i, :] - minV[i]) / (maxV[i] - minV[i]) - 1
        return data.T, maxV, minV
    else:   # 1D
        minV = np.min(data)
        maxV = np.max(data)
        if np.abs(maxV - minV) > 0.00001:
            if flag == '01':  # normalize to [0, 1]
                data = (data - minV) / (maxV - minV)
            else:
                data = 2 * (data - minV) / (maxV - minV) - 1
        return data, maxV, minV
    
import torch
import numpy as np
import pandas as pd
from torch_geometric.utils import degree
import seaborn as sns
import matplotlib.pyplot as plt

import pandas as pd
import numpy as np
from torch_geometric.utils import degree

def compute_avg_degrees_for_topk(dynamic_data, topk_nodes, labels_type):
    """
    For each subject (i.e. each element of dynamic_data) compute the average
    node‐degree over its time‐windows, but only for the given topk_nodes.
    Returns a DataFrame with columns:
      ['subject','node','avg_degree','VAS','WOMAC','group']
    where 'subject' is just the integer index in dynamic_data.
    """
    records = []
    for subj_idx, (graphs, lab) in enumerate(zip(dynamic_data, labels_type)):
        # lab is 0 or 1
        group = 'patient' if lab == 1 else 'control'

        # collect per‐window degree, vas, womac
        degs = []
        vas_vals = []
        womac_vals = []
        for g in graphs:
            # compute degree for this window
            deg = degree(g.edge_index[0], num_nodes=g.x.size(0)).cpu().numpy()  # [N]
            degs.append(deg)
            vas_vals.append(float(g.VAS))
            womac_vals.append(float(g.WOMAC))

        degs = np.stack(degs, axis=0)       # [T, N]
        mean_vas   = np.mean(vas_vals)
        mean_womac = np.mean(womac_vals)

        for node in topk_nodes:
            avg_deg = float(degs[:, node].mean())
            records.append([
                subj_idx, node, avg_deg,
                mean_vas, mean_womac,
                group
            ])

    df = pd.DataFrame(
        records,
        columns=['subject','node','avg_degree','VAS','WOMAC','group']
    )
    return df


def Eu_dis(x):
    x = np.asmatrix(x)
    aa = np.sum(np.multiply(x, x), 1)
    ab = x * x.T
    dist_mat = aa + aa.T - 2 * ab
    dist_mat[dist_mat < 0] = 0
    dist_mat = np.sqrt(dist_mat)
    dist_mat = np.maximum(dist_mat, dist_mat.T)
    return dist_mat


def hyperedge_concat(*H_list):
    """
    Concatenate multiple incidence matrices or lists of matrices.
    Skips None or empty lists.
    """
    H = None
    for h in H_list:
        # skip None or empty list
        if h is None:
            continue
        if isinstance(h, list) and len(h) == 0:
            continue
        # first valid
        if H is None:
            H = h
        else:
            # if h is a single matrix
            if not isinstance(h, list):
                H = np.hstack((H, h))
            else:
                # both H and h are lists: concatenate pairwise
                H = [np.hstack((a, b)) for a, b in zip(H, h)]
    return H


def construct_H_with_KNN_from_distance(dis_mat, k_neig, is_probH=True, m_prob=1):
    n_obj = dis_mat.shape[0]
    H = np.zeros((n_obj, n_obj))
    for center in range(n_obj):
        dm = np.array(dis_mat[center]).ravel()
        idx = np.argsort(dm)
        avg = np.average(dm)
        # ensure center in neighbor set
        if center not in idx[:k_neig]:
            idx[k_neig - 1] = center
        for node in idx[:k_neig]:
            if is_probH:
                H[node, center] = np.exp(-dm[node]**2 / (m_prob * avg)**2)
            else:
                H[node, center] = 1.0
    return H


def construct_H_with_KNN(X, K_neigs=[5], split_diff_scale=False, is_probH=True, m_prob=1):
    """
    Build hypergraph incidence matrix H from feature matrix X (N_objects x D_features).
    """
    if X.ndim != 2:
        X = X.reshape(-1, X.shape[-1])
    if isinstance(K_neigs, int):
        K_neigs = [K_neigs]
    dis = Eu_dis(X)
    H_all = [] if split_diff_scale else None
    for k in K_neigs:
        Hk = construct_H_with_KNN_from_distance(dis, k, is_probH, m_prob)
        if not split_diff_scale:
            H_all = hyperedge_concat(H_all, Hk)
        else:
            H_all.append(Hk) # type: ignore
    return H_all


def generate_G_from_H(H, variable_weight=False):
    """
    Compute adjacency-like G from hypergraph incidence H.
    For list of H, returns list of Gs.
    """
    if isinstance(H, list):
        return [generate_G_from_H(h, variable_weight) for h in H]
    Hm = np.array(H)
    # hyperedge weights
    W = np.ones(Hm.shape[1])
    # node degree
    DV = np.sum(Hm * W[np.newaxis, :], axis=1)
    # hyperedge degree
    DE = np.sum(Hm, axis=0)
    # normalization
    DV2 = np.diag(DV**-0.5)
    invDE = np.diag(DE**-1)
    # G = Dv^{-1/2} H W De^{-1} H^T Dv^{-1/2}
    return DV2 @ Hm @ np.diag(W) @ invDE @ Hm.T @ DV2

# Feature extraction from BOLD timeseries
# Computes mean, std, skewness, kurtosis per ROI per window
import scipy.stats as stats
def extract_node_features(win_ts):
    # win_ts: [W x R]
    feats = []
    for r in range(win_ts.shape[1]):
        ts_r = win_ts[:, r]
        feats.append([
            np.mean(ts_r),
            np.std(ts_r),
            stats.skew(ts_r),
            stats.kurtosis(ts_r)
        ])
    return np.array(feats)  # [R x 4]
import seaborn as sns
import matplotlib.pyplot as plt

def plot_G_heatmap(G, regions=None, title=None):
    """
    Plot heatmap of adjacency matrix G using seaborn.
    G: 2D array (R x R)
    regions: list of region names for ticks (optional)
    title: plot title (optional)
    """
    plt.figure(figsize=(10, 8))
    if regions is not None:
        sns.heatmap(G, xticklabels=regions, yticklabels=regions, cmap='viridis')
    else:
        sns.heatmap(G, cmap='viridis')
    if title:
        plt.title(title)
    plt.xlabel('Regions')
    plt.ylabel('Regions')
    plt.tight_layout()
    plt.show()
    
from sklearn.utils import resample
from random import sample, seed
def balance_dataset(all_dynamic_labels,all_dynamic_subjects, target_samples=300):
    
    seed(42)
    ctrl_idx = [i for i, lab in enumerate(all_dynamic_labels) if lab == 0]
    pat_idx = [i for i, lab in enumerate(all_dynamic_labels) if lab == 1]
    # If fewer than 20 available, use all; else random sample
    selected_ctrl = sample(ctrl_idx, min(20, len(ctrl_idx)))
    selected_pat = sample(pat_idx, min(20, len(pat_idx)))
    selected_idx = selected_ctrl + selected_pat

    balanced_subjects = [all_dynamic_subjects[i] for i in selected_idx]
    balanced_labels = [all_dynamic_labels[i] for i in selected_idx]
    print(f"Balanced to {len(selected_ctrl)} controls and {len(selected_pat)} patients ({len(selected_idx)} total)")
    return balanced_labels,balanced_subjects,selected_idx
import numpy as np

def filter_subjects_by_drug_zero(dynamic_data):
    """
    Keep only those subjects whose first‐window `.yd == 0` (i.e. Drug=0).

    Parameters
    ----------
    dynamic_data : List[List[Data]]
      Outer list over subjects, inner list over sliding‐window Data objects.
    subject_ids : List[str]
      The same length list of subject identifiers.

    Returns
    -------
    filtered_data : List[List[Data]]
    filtered_subjects : List[str]
    filtered_type_labels : List[int]
    filtered_response_labels : List[int]
    """
    filtered_data         = []
    filtered_subjects     = []
    filtered_type_labels  = []
    filtered_response_labels = []

    for graphs in dynamic_data:
        # check drug label on the first window
        drug_label = graphs[0].yd.item()
        if drug_label == 0:
            filtered_data.append(graphs)
            # rebuild the other labels from that same Data:
            filtered_type_labels .append(graphs[0].y .item())
            filtered_response_labels.append(graphs[0].yr.item())

    return (filtered_data,
            filtered_subjects,
            filtered_type_labels,
            filtered_response_labels)

import random

def balance_by_response(f_data, f_resp_labels, target_per_class=None, seed=42):
    """
    Undersample f_data so that each response label has equal number of subjects.
    
    Parameters
    ----------
    f_data : List[List[Data]]
        Subjects’ dynamic‐graph lists.
    f_resp_labels : List[int]
        Integer response label per subject (same order as f_data).
    target_per_class : int or None
        If None, we’ll undersample to the size of the smallest class.
        Otherwise, we’ll sample at most this many subjects from each class.
    seed : int
        Random seed for reproducibility.
    
    Returns
    -------
    balanced_data : List[List[Data]]
    balanced_labels : List[int]
    """
    # 1) group indices by label
    label_to_idxs = {}
    for idx, lab in enumerate(f_resp_labels):
        label_to_idxs.setdefault(lab, []).append(idx)
    
    # 2) determine how many to pick per class
    if target_per_class is None:
        target = min(len(idxs) for idxs in label_to_idxs.values())
    else:
        target = target_per_class
    
    # 3) sample
    random.seed(seed)
    picked_idxs = []
    for lab, idxs in label_to_idxs.items():
        if len(idxs) <= target:
            chosen = idxs[:]   # keep all if fewer than target
        else:
            chosen = random.sample(idxs, target)
        picked_idxs.extend(chosen)
    
    # 4) rebuild balanced lists (and keep original order)
    picked_idxs = sorted(picked_idxs)
    balanced_data   = [f_data[i]          for i in picked_idxs]
    balanced_labels = [f_resp_labels[i]   for i in picked_idxs]
    
    return balanced_data, balanced_labels


def Prepare_Data(classify_Patients,dynamic_data,labels_type,labels_drug,labels_response,plot_flag,run):
    import torch
    from collections import Counter
    from torch_geometric.loader import DataLoader
    if classify_Patients:
        f_data = dynamic_data
        labels = labels_type
            
    else:
        f_data, f_subj, f_type_labels, f_resp_labels = filter_subjects_by_drug_zero(dynamic_data)
        labels = f_resp_labels
         

    balanced_dynamic_data, balanced_labels = balance_by_response(f_data, labels,seed=run)
    if plot_flag:
        print(f"Kept {len(f_data)} subjects with Drug=0")
        print("Counts after balancing:", Counter(balanced_labels))
        Plot_Class_Dist(balanced_labels)
            
    indices = list(range(len(balanced_dynamic_data)))
    train_idx, test_idx = train_test_split(
        indices,
        test_size=0.1,
        stratify=balanced_labels,
        random_state=run
    )

    subj_train = [balanced_dynamic_data[i] for i in train_idx]
    subj_test  = [balanced_dynamic_data[i] for i in test_idx]
    lab_train = [balanced_labels[i] for i in train_idx]
    lab_test  = [balanced_labels[i] for i in test_idx]
        
    win_per = 4
    train_subjects_split, train_labels_split = split_dynamic_subjects(subj_train, lab_train, win_per)
    test_subjects_split, test_labels_split   = split_dynamic_subjects(subj_test, lab_test, win_per)

    # Create DataLoader for train and test datasets
    batch_size0 = 8
    train_loader = DataLoader(train_subjects_split, batch_size=batch_size0,shuffle=True)
    val_loader = DataLoader(test_subjects_split, batch_size=batch_size0,shuffle=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
    # Check the number of samples in the train and test loaders
    print(f'Train Samples: {len(train_subjects_split)}')
    print(f'Test Samples: {len(test_subjects_split)}')
    N_train = len(train_subjects_split)
    N_val   = len(test_subjects_split)
    
    return train_loader, val_loader, device, balanced_dynamic_data, balanced_labels,N_train,N_val


def Plot_Class_Dist(labels):
    """
    Plot count of each class label.
    labels: list or array of ints
    """
    import numpy as np
    import matplotlib.pyplot as plt

    unique_labels, counts = np.unique(labels, return_counts=True)
    plt.figure(figsize=(4,3))
    plt.bar(unique_labels, counts, color='skyblue')
    plt.xlabel('Class Labels')
    plt.ylabel('Number of Subjects')
    plt.title('Subject Count per Class')
    plt.xticks(unique_labels)
    plt.show()
    
    import numpy as np
from scipy.signal import welch
from scipy.stats import skew, kurtosis
import networkx as nx

def extract_advanced_node_features(win_ts, adj_matrix, fs=0.5):
    """
    Extracts advanced node features from BOLD time-series and graph structure.
    
    Parameters
    ----------
    win_ts : np.ndarray, shape (W, R)
        Windowed time-series: W timepoints, R ROIs.
    adj_matrix : np.ndarray, shape (R, R)
        Weighted adjacency matrix of the graph/window.
    fs : float
        Sampling frequency of the time-series (Hz). Defaults to 1.0 if unknown.
    
    Returns
    -------
    features : np.ndarray, shape (R, F)
        Advanced feature matrix: one row per ROI, columns are features.
    """
    W, R = win_ts.shape
    # Build graph once
    G = nx.from_numpy_array(adj_matrix)
    # Precompute centrality etc. on weighted graph
    try:
        eigen_cent = nx.eigenvector_centrality_numpy(G, weight='weight')
    except Exception:
        # fallback to degree-based proxy if eigen fails
        eigen_cent = {n: G.degree(n) for n in G.nodes()}
    
    feats = []
    # frequency bands for relative power
    bands = [(0.01, 0.08), (0.08, 0.15), (0.15, 0.25)]
    
    for r in range(R):
        ts_r = win_ts[:, r]
        # time-series stats
        m = np.nanmean(ts_r)
        s = np.nanstd(ts_r)
        sk = skew(ts_r, nan_policy='omit')
        kurt = kurtosis(ts_r, nan_policy='omit')
        med = np.nanmedian(ts_r)
        mn = np.nanmin(ts_r)
        mx = np.nanmax(ts_r)
        rng = mx - mn
        # autocorrelation lag 1
        if W > 1:
            ac = np.corrcoef(ts_r[:-1], ts_r[1:])[0,1]
        else:
            ac = 0.0
        # spectral: peak frequency & relative band power
        freqs, psd = welch(ts_r, fs=fs, nperseg=min(256, W))
        total_power = np.nansum(psd)
        if total_power > 0:
            peak_freq = freqs[np.nanargmax(psd)]
        else:
            peak_freq = 0.0
        band_pows = []
        for low, high in bands:
            mask = (freqs >= low) & (freqs <= high)
            band_pows.append(np.nansum(psd[mask]) / total_power if total_power > 0 else 0.0)
        # graph metrics
        degree = G.degree[r]
        strength = np.sum(adj_matrix[r])
        clustering = nx.clustering(G, r, weight='weight')
        ec = eigen_cent.get(r, 0.0)
        
        feats.append([
            m, s, sk, kurt,
            med, mn, mx, rng,
            ac, peak_freq, *band_pows,
            degree, strength, clustering, ec
        ])
    
    features = np.array(feats, dtype=float)
    # Replace NaN and inf with zero
    features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
    return features

import numpy as np
import torch

def refine_node_features(dynamic_data, corr_threshold=0.95):
    """
    Remove constant/zero-variance features and highly correlated features.
    
    Parameters
    ----------
    dynamic_data : List[List[Data]]
        List of subjects, each a list of Data objects with `x` (node features).
    corr_threshold : float
        Absolute correlation above which to drop one of the pair.
    
    Returns
    -------
    refined_data : List[List[Data]]
        Deep‐copied dynamic_data with `x` reduced to non-redundant features.
    kept_indices : List[int]
        Indices of features retained.
    """
    # 1) Gather all node-feature matrices into one big array [N_total, F]
    feat_list = []
    for subj in dynamic_data:
        for data in subj:
            x = data.x
            if isinstance(x, torch.Tensor):
                x = x.detach().cpu().numpy()
            feat_list.append(x)
    combined = np.vstack(feat_list)  # shape (N_samples, F)
    
    # 2) Identify non-zero variance features
    variances = np.nanvar(combined, axis=0)
    nonconst = np.where(variances > 0)[0].tolist()
    
    # 3) Compute correlation among non-constant features
    corr = np.corrcoef(combined[:, nonconst], rowvar=False)
    
    # 4) Find highly-correlated pairs and mark for removal
    to_drop = set()
    for i in range(len(nonconst)):
        for j in range(i+1, len(nonconst)):
            if abs(corr[i, j]) >= corr_threshold:
                # drop the second feature in the pair
                to_drop.add(nonconst[j])
                
    # 5) Final features to keep
    kept_indices = [idx for idx in nonconst if idx not in to_drop]
    
    # 6) Build new dynamic_data with reduced features
    refined_data = []
    for subj in dynamic_data:
        subj_list = []
        for data in subj:
            x = data.x
            is_tensor = isinstance(x, torch.Tensor)
            arr = x.detach().cpu().numpy() if is_tensor else np.array(x)
            # select columns
            reduced = arr[:, kept_indices]
            # replace .x
            new_x = torch.tensor(reduced, dtype=torch.float)
            data.x = new_x
            subj_list.append(data)
        refined_data.append(subj_list)
    
    return refined_data, kept_indices



import random
from sklearn.model_selection import train_test_split

def balance_multilabel_and_split(
    data,               # List[List[Data]] per subject
    labels_type,        # List[int]  0=control, 1=patient
    labels_response,    # List[int]  0/1 for patients, -1 for controls
    test_size=0.2,
    seed=42
):
    """
    1) Undersample so #controls == #patients.
    2) Within patients, undersample so #responders == #nonresponders.
    3) Stratify‐split train/test so each of the three groups
       (control, patient-resp0, patient-resp1) is balanced.
    
    Returns
    -------
    train_data, test_data : List[List[Data]]
    train_labels_type, test_labels_type : List[int]
    train_labels_resp, test_labels_resp : List[int]
    """
    # 1) Separate indices by type
    idx_ctrl = [i for i, t in enumerate(labels_type) if t == 0]
    idx_pat  = [i for i, t in enumerate(labels_type) if t == 1]
    
    # 2) Pick equal number of controls & patients
    n_ctrl = len(idx_ctrl)
    n_pat  = len(idx_pat)
    n_bal  = min(n_ctrl, n_pat)
    
    random.seed(seed)
    sel_ctrl = random.sample(idx_ctrl, n_bal)
    sel_pat  = random.sample(idx_pat,  n_bal)
    
    # 3) Within the chosen patients, split responders vs non-responders
    pat_resp0 = [i for i in sel_pat if labels_response[i] == 0]
    pat_resp1 = [i for i in sel_pat if labels_response[i] == 1]
    n0 = len(pat_resp0)
    n1 = len(pat_resp1)
    n_pat_bal = min(n0, n1)
    
    sel_pat0 = random.sample(pat_resp0, n_pat_bal)
    sel_pat1 = random.sample(pat_resp1, n_pat_bal)
    
    # 4) Our final balanced subject indices
    all_idxs = sel_ctrl + sel_pat0 + sel_pat1
    random.shuffle(all_idxs)
    
    # 5) Build combined labels for stratification
    combined = []
    for i in all_idxs:
        if labels_type[i] == 0:
            combined.append(0)
        elif labels_response[i] == 0:
            combined.append(1)
        else:
            combined.append(2)
    
    # 6) Stratified train/test split on combined
    train_idx, test_idx = train_test_split(
        all_idxs,
        test_size=test_size,
        stratify=combined,
        random_state=seed
    )
    
    # 7) Gather outputs
    def gather(idxs):
        d = [data[i]              for i in idxs]
        lt = [labels_type[i]      for i in idxs]
        lr = [labels_response[i]  for i in idxs]
        return d, lt, lr
    
    train_data, train_type, train_resp = gather(train_idx)
    test_data,  test_type,  test_resp  = gather(test_idx)
    return train_data, test_data, train_type, test_type, train_resp, test_resp



def Plot_learning_curves(all_train_losses, all_val_losses, all_train_accuracies, all_val_accuracies,all_conf_matrices_train,all_conf_matrices_val):

    import numpy as np
    # Compute **Mean & Variance** across all runs
    avg_train_losses = np.mean(np.array(all_train_losses), axis=0)
    std_train_losses = np.std(np.array(all_train_losses), axis=0)

    avg_val_losses = np.mean(np.array(all_val_losses), axis=0)
    std_val_losses = np.std(np.array(all_val_losses), axis=0)

    avg_train_accuracies = np.mean(np.array(all_train_accuracies), axis=0)
    std_train_accuracies = np.std(np.array(all_train_accuracies), axis=0)

    avg_val_accuracies = np.mean(np.array(all_val_accuracies), axis=0)
    std_val_accuracies = np.std(np.array(all_val_accuracies), axis=0)

    # Compute the **Mean & Variance Confusion Matrix**
    avg_conf_matrix_train = np.mean(np.array(all_conf_matrices_train), axis=0)
    std_conf_matrix_train = np.std(np.array(all_conf_matrices_train), axis=0)
    avg_conf_matrix_val = np.mean(np.array(all_conf_matrices_val), axis=0)
    std_conf_matrix_val = np.std(np.array(all_conf_matrices_val), axis=0)


    import numpy as np
    import matplotlib.pyplot as plt
    import seaborn as sns

    # Set high-quality font settings for academic papers
    plt.rcParams.update({
        'font.size': 12,  # General font size
        'font.family': 'serif',
        'text.usetex': False,  # Use LaTeX for high-quality fonts
        'axes.labelsize': 10,
        'axes.titlesize': 12,
        'xtick.labelsize': 12,
        'ytick.labelsize': 12,
        'legend.fontsize': 8,
        'figure.figsize': (6,3),
        'savefig.dpi': 300,
        'axes.labelpad': 10,
        'axes.titlepad': 10
    })

    # Plot **Learning Curves with Variance (Shaded)**
    fig, axes = plt.subplots(1, 2, figsize=(6,3))

    epochs = np.arange(1, len(avg_train_losses) + 1)

    # Plot Losses
    axes[0].plot(epochs, avg_train_losses, label='Train Loss', linewidth=3, color='darkcyan')
    axes[0].fill_between(epochs, avg_train_losses - std_train_losses, avg_train_losses + std_train_losses, alpha=0.6, color='darkcyan')
    axes[0].plot(epochs, avg_val_losses, label='Validation Loss',  linewidth=3, color='darkkhaki')
    axes[0].fill_between(epochs, avg_val_losses - std_val_losses, avg_val_losses + std_val_losses, alpha=0.6, color='darkkhaki')
    axes[0].set_xlabel('Epochs')
    axes[0].set_ylabel('Loss')
    axes[0].legend(frameon=False)
    axes[0].grid(False)
    axes[0].set_ylim([0,0.1])
    # axes[0].set_facecolor('white')
    axes[0].spines['right'].set_visible(False)
    axes[0].spines['top'].set_visible(False)

    # Plot Accuracies
    axes[1].plot(epochs, avg_train_accuracies, label='Train Accuracy',linewidth = 3, color='steelblue')  # Dark pink
    axes[1].fill_between(epochs, avg_train_accuracies - std_train_accuracies, avg_train_accuracies + std_train_accuracies, alpha=0.6, color='steelblue')  # Light pink for shading
    axes[1].plot(epochs, avg_val_accuracies, label='Validation Accuracy',  linewidth=3,color='orchid')
    axes[1].fill_between(epochs, avg_val_accuracies - std_val_accuracies, avg_val_accuracies + std_val_accuracies, alpha=0.6, color='orchid')
    axes[1].set_xlabel('Epochs')
    axes[1].set_ylabel('Accuracy')
    axes[1].set_ylim([0,1])
    axes[1].legend(frameon=False)
    axes[1].grid(False)
    # axes[1].set_facecolor('white')
    axes[1].spines['right'].set_visible(False)
    axes[1].spines['top'].set_visible(False)

    plt.tight_layout()
    plt.savefig(f'learning_curves.png', format='png', dpi=500)
    plt.show()

    # **Plot Confusion Matrix with Mean ± Variance**
    plt.figure(figsize=(3,3))
    annot = np.array([
        [f"{mean:.1f}\n± {std:.1f}" for mean, std in zip(row_mean, row_std)]
        for row_mean, row_std in zip(avg_conf_matrix_train, std_conf_matrix_train)
    ])
    sns.heatmap(avg_conf_matrix_train, annot=annot, fmt="", cmap="GnBu",cbar=False,vmin=0,vmax=64,   # Default colormap
                xticklabels=['Non Addict', 'Addict'], 
                yticklabels=['Non Addict', 'Addict'], 
                annot_kws={"size": 16}, linewidths=1, square=True,linecolor='black')
    plt.xticks(fontsize=10)  # ✅ set font size for x-tick labels
    plt.yticks(fontsize=10)  # ✅ set font size for y-tick labels

    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.title('Confusion Matrix for Training Set', fontsize=10)
    plt.tight_layout()
    plt.savefig(f'confusion_matrix_training.png', format='png', dpi=500)
    plt.show()

    # Plot for Validation Set
    plt.figure(figsize=(3,3))
    annot = np.array([
        [f"{mean:.1f}\n± {std:.1f}" for mean, std in zip(row_mean, row_std)]
        for row_mean, row_std in zip(avg_conf_matrix_val, std_conf_matrix_val)
    ])
    sns.heatmap(avg_conf_matrix_val, annot=annot, fmt="",  cmap="GnBu",cbar=False,vmin=0,vmax=24,  # Default colormap
                xticklabels=['Non Addict', 'Addict'], 
                yticklabels=['Non Addict', 'Addict'],
                annot_kws={"size": 16}, linewidths=1, square=True,linecolor='black')

    plt.xticks(fontsize=10)  # ✅ set font size for x-tick labels
    plt.yticks(fontsize=10)  # ✅ set font size for y-tick labels

    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.title('Confusion Matrix for Validation Set', fontsize=10)
    plt.tight_layout()
    plt.savefig(f'confusion_matrix_validation_.png', format='png', dpi=500)
    plt.show()



def Plot_only_learning_curves(all_train_losses, all_val_losses, all_train_accuracies, all_val_accuracies):

    import numpy as np
    # Compute **Mean & Variance** across all runs
    avg_train_losses = np.mean(np.array(all_train_losses), axis=0)
    std_train_losses = np.std(np.array(all_train_losses), axis=0)

    avg_val_losses = np.mean(np.array(all_val_losses), axis=0)
    std_val_losses = np.std(np.array(all_val_losses), axis=0)

    avg_train_accuracies = np.mean(np.array(all_train_accuracies), axis=0)
    std_train_accuracies = np.std(np.array(all_train_accuracies), axis=0)

    avg_val_accuracies = np.mean(np.array(all_val_accuracies), axis=0)
    std_val_accuracies = np.std(np.array(all_val_accuracies), axis=0)
    print('Training accuracies for Type:')
    print(avg_train_losses[-1],std_train_losses[-1])
    print('Val accuracies for Type:')
    print(avg_val_losses[-1],std_val_losses[-1])
    print('Training accuracies for Res:')
    print(avg_train_accuracies[-1],std_train_accuracies[-1])
    print('Val accuracies for Type:')
    print(avg_val_accuracies[-1],std_val_accuracies[-1])
    import numpy as np
    import matplotlib.pyplot as plt
    import seaborn as sns

    # Set high-quality font settings for academic papers
    plt.rcParams.update({
        'font.size': 12,  # General font size
        'font.family': 'serif',
        'text.usetex': False,  # Use LaTeX for high-quality fonts
        'axes.labelsize': 10,
        'axes.titlesize': 12,
        'xtick.labelsize': 12,
        'ytick.labelsize': 12,
        'legend.fontsize': 8,
        'figure.figsize': (6,3),
        'savefig.dpi': 300,
        'axes.labelpad': 10,
        'axes.titlepad': 10
    })

    # Plot **Learning Curves with Variance (Shaded)**
    fig, axes = plt.subplots(1, 2, figsize=(5,2.5), facecolor='white')

    epochs = np.arange(1, len(avg_train_losses) + 1)
    print(epochs)
    # Plot Losses
    axes[0].plot(epochs, avg_train_losses, label='Train Accuracy', linewidth=3, color='darkcyan')
    axes[0].fill_between(epochs, avg_train_losses - std_train_losses, avg_train_losses + std_train_losses, alpha=0.7, color='darkcyan')
    axes[0].plot(epochs, avg_val_losses, label='Validation Accuracy',  linewidth=3, color='darkkhaki')
    axes[0].fill_between(epochs, avg_val_losses - std_val_losses, avg_val_losses + std_val_losses, alpha=0.7, color='darkkhaki')
    axes[0].set_xlabel('Epochs')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend(frameon=False)
    axes[0].grid(False)
    axes[0].set_ylim([0,1])
    # axes[0].set_facecolor('white')
    # axes[0].spines['right'].set_visible(False)
    # axes[0].spines['top'].set_visible(False)
    axes[0].set_facecolor('white')  # Explicitly set axes background to white
    axes[0].spines['left'].set_visible(True)
    axes[0].spines['bottom'].set_visible(True)
    axes[0].spines['bottom'].set_color('black')
    axes[0].xaxis.label.set_color('black')
    axes[0].tick_params(axis='x', colors='black')

    # Plot Accuracies
    axes[1].plot(epochs, avg_train_accuracies, label='Train Loss',linewidth = 3, color='steelblue')  # Dark pink
    axes[1].fill_between(epochs, avg_train_accuracies - std_train_accuracies, avg_train_accuracies + std_train_accuracies, alpha=0.7, color='steelblue')  # Light pink for shading
    axes[1].plot(epochs, avg_val_accuracies, label='Validation Loss',  linewidth=3,color='orchid')
    axes[1].fill_between(epochs, avg_val_accuracies - std_val_accuracies, avg_val_accuracies + std_val_accuracies, alpha=0.7, color='orchid')
    axes[1].set_xlabel('Epochs')
    axes[1].set_ylabel('Loss')
    axes[1].set_ylim([0,0.2])
    axes[1].set_facecolor('white')  # Explicitly set axes background to white
    axes[1].legend(frameon=False)
    axes[1].grid(False)
    # axes[1].set_facecolor('white')
    axes[1].spines['right'].set_visible(False)
    axes[1].spines['top'].set_visible(False)

    plt.tight_layout()
    for ax in axes:
        # Only show left & bottom
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_visible(True)
        ax.spines['bottom'].set_visible(True)
        # Make them a bit thicker & black
        ax.spines['left'].set_linewidth(1.2)
        ax.spines['bottom'].set_linewidth(1.2)
        ax.spines['left'].set_color('black')
        ax.spines['bottom'].set_color('black')
        # And make sure ticks are on those spines
        ax.tick_params(axis='x', color='black', labelcolor='black')
        ax.tick_params(axis='y', color='black', labelcolor='black')
    plt.savefig(f'learning_curves.png', format='png', dpi=500, bbox_inches='tight')
    plt.show()


def Plot_ROC_curve(all_tprs, all_aucs, fpr_grid):
    mean_tpr = np.mean(all_tprs, axis=0)
    std_tpr = np.std(all_tprs, axis=0)
    mean_auc = np.mean(all_aucs)
    std_auc = np.std(all_aucs)

    # Plot mean ROC with variance band
    plt.figure(figsize=(3,3))
    plt.plot(fpr_grid, mean_tpr, color='olive',
            label=f'Mean ROC (AUC = {mean_auc:.2f} ± {std_auc:.2f})')
    plt.fill_between(fpr_grid,
                    np.clip(mean_tpr - std_tpr, 0, 1),
                    np.clip(mean_tpr + std_tpr, 0, 1),
                    color='darkkhaki', alpha=0.2)
    plt.plot([0,1], [0,1], linestyle='--', color='gray')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve over Multiple Runs')
    plt.legend(loc='lower right')
    plt.tight_layout()
    plt.show()

def sparsify_proportional(edge_index: torch.LongTensor,
                          edge_attr: torch.Tensor,
                          prop: float):
    """
    Keep only the largest `prop` fraction of edges by absolute weight.

    Parameters
    ----------
    edge_index : LongTensor[2, E]
      The source/destination index pairs for your E edges.
    edge_attr : Tensor[E]
      The corresponding edge weights (can be positive or negative).
    prop : float
      Fraction of edges to keep (0 < prop <= 1.0). E.g. 0.1 keeps top 10%.

    Returns
    -------
    edge_index_s : LongTensor[2, E']
    edge_attr_s  : Tensor[E']
    """
    E = edge_attr.size(0)
    # how many edges to keep
    k = max(1, int(round(prop * E)))
    # get absolute weights
    w = edge_attr.abs()
    # indices of the top-k weights
    topk_idxs = torch.topk(w, k, largest=True).indices
    # build mask
    mask = torch.zeros(E, dtype=torch.bool, device=edge_attr.device)
    mask[topk_idxs] = True
    # filter
    return edge_index[:, mask], edge_attr[mask]

 
def plot_subject_dynamic(subject_data, subject_id, regions=None, n_cols=4, figsize=(12, 6)):
    """
    Plot heatmaps of dynamic adjacency matrices for a single subject.
    subject_data: list of Data objects for one subject
    subject_id: identifier string
    regions: list of region labels for tick names (optional)
    n_cols: number of columns in the plot grid
    figsize: size of the entire figure
    """
    n_windows = len(subject_data)
    n_rows = int(np.ceil(n_windows / n_cols))
    fig, axes = plt.subplots(2, 4, figsize=figsize)
    axes = axes.flatten()
    for i, data in enumerate(subject_data):
        # reconstruct adjacency matrix
        
        edge_index, edge_attr = sparsify_proportional(data.edge_index, data.edge_attr, prop=0.1)
        edge_index = edge_index.numpy()
        edge_attr = edge_attr.numpy()
        R = len(regions) if regions is not None else int(np.sqrt(len(edge_attr)))
        G = np.zeros((R, R))
        G[edge_index[0], edge_index[1]] = edge_attr
        np.fill_diagonal(G, 0)
        ax = axes[i]
        if regions is not None:
            sns.heatmap(G, ax=ax, cmap = 'PuBuGn',cbar=False, xticklabels=regions, yticklabels=regions)
        else:
            sns.heatmap(G, ax=ax, cmap = 'PuBuGn', cbar=False)
        ax.set_title(f"Window {i}", fontsize=14)
        ax.axis('off')
    # hide unused axes
    for j in range(n_windows, len(axes)):
        axes[j].axis('off')
    plt.tight_layout()
    plt.show()
    
from sklearn.model_selection import train_test_split
def split_dataset(balanced_dynamic_data, test_size=0.2, random_state=42):
    # Extract labels and data for splitting
    labels = [data[0].y.item() for data in balanced_dynamic_data]
    
    # Train-test split: 80% for training and 20% for testing
    train_data, test_data = train_test_split(balanced_dynamic_data, test_size=test_size, stratify=labels, random_state=random_state)
    
    return train_data, test_data

import matplotlib.pyplot as plt

def plot_learning_curves(train_losses, val_losses, train_accuracies, val_accuracies, save_path="learning_curves.png"):
    """
    Plot learning curves for loss and accuracy.

    Parameters:
        train_losses (list): List of training loss values for each epoch.
        val_losses (list): List of validation loss values for each epoch.
        train_accuracies (list): List of training accuracy values for each epoch.
        val_accuracies (list): List of validation accuracy values for each epoch.
        save_path (str): File path to save the plot.
    """
    plt.rcParams.update({
        'font.size': 14,
        'font.family': 'serif',
        'axes.titlesize': 16,
        'axes.labelsize': 14,
        'lines.linewidth': 2.5,
        'legend.fontsize': 12,
        'axes.grid': True,
        'grid.alpha': 0.3,
        'figure.figsize': (10, 6)
    })

    epochs = range(1, len(train_losses) + 1)

    # Create subplots
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))

    # Loss Plot
    axes[0].plot(epochs, train_losses, label='Train Loss', linestyle='-', marker='o')
    axes[0].plot(epochs, val_losses, label='Validation Loss', linestyle='--', marker='s')
    axes[0].set_xlabel('Epochs')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Learning Curve: Loss')
    axes[0].legend()
    axes[0].grid(True, linestyle='--', alpha=0.6)

    # Accuracy Plot
    axes[1].plot(epochs, train_accuracies, label='Train Accuracy', linestyle='-', marker='o')
    axes[1].plot(epochs, val_accuracies, label='Validation Accuracy', linestyle='--', marker='s')
    axes[1].set_xlabel('Epochs')
    axes[1].set_ylabel('Accuracy')
    axes[1].set_title('Learning Curve: Accuracy')
    axes[1].legend()
    axes[1].grid(True, linestyle='--', alpha=0.6)

    # Adjust layout and save the plot
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight', pad_inches=0.1)
    plt.show()

def split_dynamic_subjects(subjects_list, labels_list, windows_per_subject=2):
    """
    Split each original subject (with many windows) into multiple pseudo-subjects,
    each containing exactly windows_per_subject consecutive graphs.
    Returns new_subjects_list, new_labels_list.
    """
    new_subjects = []
    new_labels = []
    for subj_graphs, label in zip(subjects_list, labels_list):
        # slide non-overlapping chunks of size windows_per_subject
        for i in range(0, len(subj_graphs), windows_per_subject):
            chunk = subj_graphs[i:i+windows_per_subject]
            if len(chunk) == windows_per_subject:
                new_subjects.append(chunk)
                new_labels.append(label)
    return new_subjects, new_labels

def Plot_ROC(fpr,tpr,roc_auc):
    import matplotlib.pyplot as plt
    plt.figure(figsize=(4,3))
    plt.plot(fpr, tpr, color='b', label=f'ROC curve (AUC = {roc_auc:.2f})')
    plt.plot([0,1], [0,1], 'r--', label='Chance')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend(loc='lower right')
    plt.grid(True)
    plt.show()

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from nilearn import datasets, plotting
from nilearn.image import load_img, new_img_like
from matplotlib.colors import ListedColormap

def plot_top_rois_by_index(
    node_indices,      # list of 0-based AAL indices, e.g. [3, 10, 42]
    colors,            # list of same length of matplotlib‐compatible colors
    output_file='top_rois_aal.png',
    cut_coords=None,   # pass None for auto‐cuts
):
    # 1) Fetch atlas
    aal = datasets.fetch_atlas_aal()
    atlas_img  = load_img(aal.maps)
    atlas_data = atlas_img.get_fdata().astype(int) # type: ignore
    labels     = aal.labels

    # 2) Build code_map
    codes = np.unique(atlas_data)
    codes = codes[codes != 0]; codes.sort()
    code_map = {i: int(c) for i, c in enumerate(codes)}

    # 3) Paint your top‐rois into one volume
    colored_vol = np.zeros_like(atlas_data, dtype=int)
    for rank, idx in enumerate(node_indices, start=1):
        mask = (atlas_data == code_map[idx])
        colored_vol[mask] = rank

    colored_img = new_img_like(atlas_img, colored_vol)

    # 4) Plot
    bg = datasets.load_mni152_template()
    fig = plt.figure(figsize=(8, 6))

    cmap = ListedColormap(colors[:len(node_indices)])
    display = plotting.plot_glass_brain(
        colored_img,
        bg_img=bg,
        cmap=cmap,
        vmin=1, vmax=len(node_indices),
        alpha=0.7,
        draw_cross=False,
        annotate=False,
        colorbar=False,
        cut_coords=cut_coords,
        title="Top AAL Regions",
        black_bg=False,
        figure=fig
    )
    

    # 5) Reserve space on the right for the legend
    fig.subplots_adjust(right=0.75)

    # 6) Build and add the legend
    patches = []
    for rank, idx in enumerate(node_indices, start=1):
        patches.append(
            mpatches.Patch(color=colors[rank-1],
                           label=f"{labels[idx]} (rank {rank})")
        )
    fig.legend(
        handles=patches,
        loc='center right',
        bbox_to_anchor=(0.98, 1),
        fontsize='small',
        frameon=False
    )

    # 7) Save and show
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"Saved plot to {output_file}")

import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt
from nilearn import datasets, plotting
from nilearn.image import load_img, new_img_like

def plot_single_aal_roi(selected_label):
    """Plot one AAL ROI by name, fixing the ROI‐index→code mapping."""
    # 1) Load atlas and labels
    aal = datasets.fetch_atlas_aal()
    atlas_img  = load_img(aal.maps)      # 3D labelmap
    atlas_data = atlas_img.get_fdata().astype(int) # type: ignore
    labels     = aal.labels              # list of 116 names

    # 2) List the nonzero codes in the volume
    codes = np.unique(atlas_data)
    codes = codes[codes != 0]            # drop background 0
    codes.sort()
    if len(codes) != len(labels):
        print(f"Warning: found {len(codes)} ROI‐codes but {len(labels)} labels")

    # 3) Build index→code map
    code_map = {i: int(c) for i, c in enumerate(codes)}  # region idx 0→codes[0], etc.

    # 4) Find your label index in `labels`
    if selected_label not in labels:
        raise ValueError(f"Label '{selected_label}' not in AAL labels")
    idx = labels.index(selected_label)

    # 5) Extract the correct binary mask
    code_val = code_map[idx]
    mask3d   = (atlas_data == code_val).astype(int)
    print(f"ROI '{selected_label}' uses code {code_val}, voxels = {mask3d.sum()}")

    if mask3d.sum() == 0:
        print("Empty mask!  Check the label name or atlas file.")
        return

    mask_img = new_img_like(atlas_img, mask3d)

    # 6) Plot on the MNI152 background
    bg = datasets.load_mni152_template()
    plotting.plot_roi(
        mask_img,
        bg_img=bg,
        display_mode='ortho',
        cut_coords=None,  # auto cuts
        title=f"AAL ROI: {selected_label}",
        cmap='autumn',
        colorbar=True,
        annotate=False,
        draw_cross=False,
        alpha=0.7
    )
    plt.show()



def subject_avg_degree(subject_graphs, num_nodes, weighted=False, flag_pos=True):
    from torch_scatter import scatter
    """
    Compute the average degree per node over all windows, 
    but only counting positive edges if flag_pos=True, else only negative edges.
    
    - subject_graphs: list of torch_geometric Data objects
    - num_nodes: total number of nodes in each graph
    - weighted: if True, sum the actual edge_attr; else count each edge as 1.0
    - flag_pos: if True, only edges with attr>0 are counted; else only edges with attr<0
    """
    degs = []
    for data in subject_graphs:
        # get raw edge info
        src = data.edge_index[0]
        w   = data.edge_attr.clone()
        # 1) filter by sign
        if flag_pos:
            mask = w > 0
        else:
            mask = w < 0
            w = -w  # flip sign so negative edges contribute positive weight
        
        src = src[mask]
        w   = w  [mask]
        
        # 2) choose weighting
        if not weighted:
            w = torch.ones_like(w)
        
        # 3) sum per source (or destination if you like in-degree)
        deg = scatter(w, src, dim=0, dim_size=num_nodes, reduce='sum')
        degs.append(deg.cpu().numpy())
    return np.mean(degs, axis=0)  # [num_nodes]


def plot_bar_difference(dynamic_data, labels_type,top10_nodes,region_labels,flag,flag_degree,flag_pos):
    # --- 1) split your dynamic_data into patient vs control lists of subject_graphs:
    controls = []
    patients = []
    for subj_graphs, label in zip(dynamic_data, labels_type):
        if label == 0:
            controls.append(subj_graphs)
        elif label == 1:
            patients.append(subj_graphs)

    # --- 2) compute subject‐level avg‐degree vectors
    num_nodes = 116
    ctrl_degs = np.stack([subject_avg_degree(g, num_nodes,weighted=False,flag_pos=flag_pos) for g in controls])   # shape (n_ctrl,116)
    pat_degs  = np.stack([subject_avg_degree(g, num_nodes,weighted=False,flag_pos=flag_pos) for g in patients])   # shape (n_pat ,116)
    
    
    if flag == 1:
        color1 = 'darkcyan'
        color2 = 'darkkhaki'
            # --- 3) group‐level mean & std
        ctrl_mean = ctrl_degs.mean(axis=0)
        ctrl_std  = ctrl_degs.std(axis=0)
        pat_mean  = pat_degs.mean(axis=0)
        pat_std   = pat_degs.std(axis=0)
        # 1) Select only the Top-10 entries:
        ctrl_m10 = ctrl_mean[top10_nodes]
        ctrl_s10 = ctrl_std [top10_nodes]/3
        pat_m10  = pat_mean [top10_nodes]
        pat_s10  = pat_std  [top10_nodes]/3
    else:
        color1 = 'steelblue'
        color2 = 'pink'
            # --- 3) group‐level mean & std
        ctrl_mean = ctrl_degs.mean(axis=0)
        ctrl_std  = ctrl_degs.std(axis=0)
        pat_mean  = pat_degs.mean(axis=0)
        pat_std   = pat_degs.std(axis=0)
        # 1) Select only the Top-10 entries:
        ctrl_m10 = ctrl_mean[top10_nodes]
        ctrl_s10 = ctrl_std [top10_nodes]
        pat_m10  = pat_mean [top10_nodes]
        pat_s10  = pat_std  [top10_nodes]

    
    if flag == 0:
        lower = np.clip(ctrl_m10 - ctrl_s10, 0, None)        # no value below 0
        upper = ctrl_m10 + ctrl_s10
        err_lower = ctrl_m10 - lower
        err_upper = upper - ctrl_m10
        yerr_ctrl = [err_lower, err_upper]
        
        lower = np.clip(pat_m10 - pat_s10, 0, None)        # no value below 0
        upper = pat_m10 + pat_s10
        err_lower = pat_m10 - lower
        err_upper = upper - pat_m10
        yerr_pat = [err_lower, err_upper]
    else:
        lower = np.clip(ctrl_m10 - ctrl_s10, 0, None)        # no value below 0
        upper = ctrl_m10 + ctrl_s10
        err_lower = (ctrl_m10 - lower)
        err_upper = (upper - ctrl_m10)
        yerr_ctrl = [err_lower, err_upper]
        
        lower = np.clip(pat_m10 - pat_s10, 0, None)        # no value below 0
        upper = pat_m10 + pat_s10
        err_lower = (pat_m10 - lower)
        err_upper = (upper - pat_m10)
        yerr_pat = [err_lower, err_upper]
        

    # 2) Plot them side-by-side
    x = np.arange(len(top10_nodes))
    width = 0.35

    fig, ax = plt.subplots(figsize=(6,4))

    ax.bar(x - width/2, pat_m10, width, yerr=yerr_pat,
        label='Patients', facecolor = color1, alpha=0.8, capsize=4)
    ax.bar(x + width/2, ctrl_m10, width, yerr=yerr_ctrl,
        label='Controls', facecolor = color2,alpha=0.8, capsize=4)

    # 3) Label ticks by node index or region name
    ax.set_xticks(x)
    try:
        # if you have a region_labels list of length 116
        labels = [region_labels[i] for i in top10_nodes]
        ax.set_xticklabels(labels, rotation=45, ha='right')
        ax.set_xlabel('ROI (AAL region)')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_visible(True)
        ax.spines['bottom'].set_visible(True)
        # Make them a bit thicker & black
        ax.spines['left'].set_linewidth(1.2)
        ax.spines['bottom'].set_linewidth(1.2)
        ax.spines['left'].set_color('black')
        ax.spines['bottom'].set_color('black')
        # And make sure ticks are on those spines
        ax.tick_params(axis='x', color='black', labelcolor='black')
        ax.tick_params(axis='y', color='black', labelcolor='black')
        
    except NameError:
        ax.set_xticklabels(top10_nodes, rotation=45, ha='right')
        ax.set_xlabel('Node index')

    ax.set_ylabel('Mean Degree ± SD')
    if flag == 1:
        ax.set_title('Most Important ROI: Patients vs. Controls')
        if flag_degree == 1:   
            if flag_pos == 1: 
                plt.savefig('top_10_nodes_Degree_positive.png', dpi=500, bbox_inches='tight', format='png')
            else:
                plt.savefig('top_10_nodes_Degree_negative.png', dpi=500, bbox_inches='tight', format='png')
        else:
            if flag_pos == 1: 
                plt.savefig('top_10_nodes_Local_Efficiency_positive.png', dpi=500, bbox_inches='tight', format='png')
            else:
                plt.savefig('top_10_nodes_Local_Efficiency_negative.png', dpi=500, bbox_inches='tight', format='png')
            plt.savefig('top_10_nodes_Local_Efficiency.png', dpi=500, bbox_inches='tight', format='png')
        ax.legend(frameon=False)
        plt.legend().remove()
        plt.tight_layout()
        plt.show()
    else:
        ax.set_title('Less Important ROI: Patients vs. Controls')
        if flag_degree == 1:
            if flag_pos == 1:
                plt.savefig('bottom_10_nodes_Degree_positive.png', dpi=500, bbox_inches='tight', format='png')
            else:   
                plt.savefig('bottom_10_nodes_Degree_negative.png', dpi=500, bbox_inches='tight', format='png')
            
        else:
            if flag_pos == 1:
                plt.savefig('bottom_10_nodes_Local_Efficiency_positive.png', dpi=500, bbox_inches='tight', format='png')
            else:
                plt.savefig('bottom_10_nodes_Local_Efficiency_negative.png', dpi=500, bbox_inches='tight', format='png')
                
        ax.legend(frameon=False, loc='upper left')
        plt.legend().remove()
        plt.tight_layout()
        plt.show()
        
import numpy as np
import networkx as nx
import torch

import numpy as np
import torch
import networkx as nx

def subject_avg_clustering_coeff(subject_graphs,
                                 num_nodes,
                                 weighted=False,
                                 flag_pos=True):
    """
    Compute the average local clustering coefficient per node over all windows,
    but only counting positive edges if flag_pos=True, else only negative edges.

    Parameters
    ----------
    subject_graphs : list of torch_geometric.data.Data
        Each Data has .edge_index (2 x E) and .edge_attr (E,)
    num_nodes : int
        Total number of ROIs / graph nodes.
    weighted : bool (default=False)
        If True, uses edge_attr magnitudes as weights in the clustering formula;
        otherwise, treats each edge as weight=1.
    flag_pos : bool (default=True)
        If True, only keep edges with attr>0; else only edges with attr<0.

    Returns
    -------
    numpy.ndarray, shape (num_nodes,)
        The per‐node average clustering coefficient over all windows.
    """
    all_cc = []
    for data in subject_graphs:
        # pull out edges + weights
        E_idx  = data.edge_index
        E_attr = data.edge_attr.clone()

        # 1) filter by sign
        if flag_pos:
            mask = E_attr > 0
            w = E_attr[mask]
        else:
            mask = E_attr < 0
            w = -E_attr[mask]  # flip so positive weights

        src = E_idx[0, mask].cpu().numpy().astype(int)
        dst = E_idx[1, mask].cpu().numpy().astype(int)
        if weighted:
            w = w.cpu().numpy().astype(float)
        else:
            w = None

        # 2) build an (undirected) NetworkX graph
        G = nx.Graph()
        G.add_nodes_from(range(num_nodes))
        if weighted:
            edges = [(u, v, {'weight': ww}) for u, v, ww in zip(src, dst, w)] # type: ignore
            G.add_edges_from(edges)
            cc_dict = nx.clustering(G, weight='weight')
        else:
            edges = list(zip(src, dst))
            G.add_edges_from(edges)
            cc_dict = nx.clustering(G)  # unweighted

        # 3) extract into a vector of length num_nodes
        cc_vec = np.array([cc_dict.get(i, 0.0) for i in range(num_nodes)], dtype=float) # type: ignore
        all_cc.append(cc_vec)

    # 4) average across windows
    return np.mean(all_cc, axis=0)

  
import matplotlib.pyplot as plt
def Plot_Main_Bar_TopNodes(names10, counts10,flag_pos):
    # Set high-quality font settings for academic papers
    import matplotlib.pyplot as plt
    import seaborn as sns  # For better aesthetics

    plt.rcParams.update({
        'font.size': 12,  # General font size
        'font.family': 'serif',
        'text.usetex': False,  # Use LaTeX for high-quality fonts
        'axes.labelsize': 10,
        'axes.titlesize': 12,
        'xtick.labelsize': 12,
        'ytick.labelsize': 12,
        'legend.fontsize': 8,
        'figure.figsize': (6,3),
        'savefig.dpi': 300,
        'axes.labelpad': 10,
        'axes.titlepad': 10
    })


    # Assuming names10 and counts10 are defined (e.g., names10 = list of node names, counts10 = list of counts)
    # Example data for demonstration (replace with your actual data)
    # names10 = ['Node A', 'Node B', 'Node C', 'Node D', 'Node E', 'Node F', 'Node G', 'Node H', 'Node I', 'Node J']
    # counts10 = [50, 45, 40, 35, 30, 25, 20, 15, 10, 5]

    # Create the figure and axis
    fig, ax = plt.subplots(figsize=(4,3), facecolor='white')  # Slightly larger figure for clarity

    # Define a color palette (using a gradient for visual appeal)
    colors = sns.color_palette("blend:#7AB,#EDA", n_colors=6)[::-1]  # Reverse for darker colors at top

    # Plot the horizontal bar chart
    bars = ax.barh(names10[::-1], counts10[::-1], color=colors, edgecolor='black')

    # Customize the plot
    ax.set_xlabel('Count', fontsize=10, weight='bold')
    ax.set_title('Top 10 Most Frequently Selected Nodes', fontsize=16, weight='bold', pad=15)

    # Add grid lines for better readability
    ax.grid(False)
    ax.set_axisbelow(False)  # Ensure grid lines are behind bars

    # Improve y-axis labels
    ax.set_yticks(range(len(names10)))
    ax.set_yticklabels(names10[::-1], fontsize=9)
    ax.set_facecolor('white')  # Explicitly set axes background to white

    # Adjust layout to prevent clipping
    plt.tight_layout()

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_visible(True)
    ax.spines['bottom'].set_visible(True)
    # Make them a bit thicker & black
    ax.spines['left'].set_linewidth(1.2)
    ax.spines['bottom'].set_linewidth(1.2)
    ax.spines['left'].set_color('black')
    ax.spines['bottom'].set_color('black')
    # And make sure ticks are on those spines
    ax.tick_params(axis='x', color='black', labelcolor='black')
    ax.tick_params(axis='y', color='black', labelcolor='black')

    # Save the plot as a high-quality PNG
    if flag_pos:
        plt.savefig('top_10_nodes_positive.png', dpi=500, bbox_inches='tight', format='png')
    else:
        plt.savefig('top_10_nodes_negative.png', dpi=500, bbox_inches='tight', format='png')

    # Show the plot
    plt.show()

def Plot_Hist_topK_nodes(names,counts, region_labels):

    # Set high-quality font settings for academic papers
    plt.rcParams.update({
        'font.size': 12,  # General font size
        'font.family': 'serif',
        'text.usetex': False,  # Use LaTeX for high-quality fonts
        'axes.labelsize': 10,
        'axes.titlesize': 12,
        'xtick.labelsize': 12,
        'ytick.labelsize': 12,
        'legend.fontsize': 8,
        'figure.figsize': (6,3),
        'savefig.dpi': 300,
        'axes.labelpad': 10,
        'axes.titlepad': 10
    })

    plt.figure(figsize=(12, 4))
    plt.bar(names, counts)
    plt.xticks(rotation=90, fontsize=8)
    plt.ylabel('Count')
    plt.title('Frequency of Nodes in Top-K Across All Subjects')
    plt.tight_layout()
    plt.show()
    
from torch_scatter import scatter
def compute_global_node_importance_via_attention(
    model,
    dynamic_graphs,flag_pos
):
    """
    For each time‐windowed graph, run the first GATConv with return_attention_weights=True,
    aggregate per‐node attention, then average those scores over time.

    Returns:
      global_imp: 1D numpy array of length N_nodes,
                  where global_imp[i] is the mean attention received by node i.
    """
    model.eval()
    all_node_scores = []
    with torch.no_grad():
        i=0
        for i in range(len(dynamic_graphs)):
            # move to device
            
            x = dynamic_graphs[i].x             # [N, F]
            if torch.isnan(x).any():
                x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
            
            edge_index = dynamic_graphs[i].edge_index  # [2, E]
            i=i+1
            # forward pass through conv1 only, grabbing attention
            # returns: (out_feats, (edge_index_used, att_weights))
            if flag_pos:
                out_feats, (e_idx, attn) = model.conv1(
                    x, edge_index, return_attention_weights=True
                )
            else:
                out_feats, (e_idx, attn) = model.conv3(
                    x, edge_index, return_attention_weights=True
                )
            # attn: [E, heads] → average across heads → [E]
            attn_mean = attn.mean(dim=1)

            # aggregate attention *received* by each target node
            # e_idx[1] are the destination nodes of each edge
            node_score = scatter(
                attn_mean,               # [E]
                e_idx[1],                # index into nodes
                dim=0,                   # aggregate per node
                dim_size=x.size(0),      # number of nodes
                reduce="mean"             # or 'mean' if you prefer
            )                         # → [N]
            all_node_scores.append(node_score.cpu())

    # stack over time: [T, N]
    scores = torch.stack(all_node_scores, dim=0)
    # average across time windows: [N]
    global_imp = scores.mean(dim=0).numpy()
    return global_imp


def Node_importance_attention(model,all_subjects , flag_pos):
    from collections import Counter
    Topk_Nodes = []
    for subjgraph in all_subjects:

        global_importance = compute_global_node_importance_via_attention(
        model,subjgraph , flag_pos)

        # now you can rank them:
        import numpy as np
    
        topk = np.argsort(global_importance)[::-1][:10]
        Topk_Nodes.append(topk)
        
    flat = [node for subj_topk in Topk_Nodes for node in subj_topk]
    counter = Counter(flat)
    return counter

def build_feature_matrix(dynamic_data, top10_nodes, flag_pos=True, num_nodes=116):
    n_subjects = len(dynamic_data)
    k = len(top10_nodes)
    X = np.zeros((n_subjects, k ), dtype=float)
    idx = np.array(top10_nodes, dtype=int)

    for i, subj_graphs in enumerate(dynamic_data):
        deg = subject_avg_degree(subj_graphs, num_nodes,  weighted=True, flag_pos=flag_pos)
        # cc  = subject_avg_clustering_coeff(subj_graphs, num_nodes,weighted=False,flag_pos=flag_pos)
        X[i, :k]        = deg[idx]
        # X[i, k:]        = cc [idx]

    return X

