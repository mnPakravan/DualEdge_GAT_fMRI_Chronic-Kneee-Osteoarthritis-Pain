# Step 1: Define the Advanced Dynamic GNN Model
import torch
from torch.nn import Linear
from torch import nn
from torch.nn import Sequential, ReLU, Dropout, BatchNorm1d
from torch_geometric.nn import global_max_pool
import torch.nn.functional as F
from torch_geometric.nn import APPNP, GCNConv, GINConv, SAGEConv, GraphConv, TransformerConv, ChebConv, GATConv, SGConv, GeneralConv
import torch.nn as nn
from torch_geometric.nn import MessagePassing, GCNConv, BatchNorm
from torch_geometric.nn import global_mean_pool, TopKPooling
from torch_geometric.nn import SAGPooling, ASAPooling

class SqueezeExcitation(nn.Module):
    def __init__(self, channels, reduction=16):
        super(SqueezeExcitation, self).__init__()
        self.fc1 = nn.Linear(channels, channels // reduction)
        self.fc2 = nn.Linear(channels // reduction, channels)

    def forward(self, x):
        scale = torch.mean(x, dim=0, keepdim=True)
        scale = F.relu(self.fc1(scale))
        scale = torch.sigmoid(self.fc2(scale))
        return x * scale

class DualEdge_GAT(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, seq_len, num_classes,heads=2, dropout=0.5, batch_size=32):
        super(DualEdge_GAT, self).__init__()

        self.seq_len = seq_len
        self.hidden_channels = hidden_channels
        self.dropout = dropout
        self.batch_size = batch_size
        self.heads = heads

        # Define GAT layers for spatial encoding
        self.conv1 = GATConv(in_channels, hidden_channels, heads=heads, concat=True)
        self.bn1 = BatchNorm(hidden_channels * heads)  # Adjusted to match the GAT output

        self.conv2 = GATConv(hidden_channels * heads, hidden_channels, heads=heads, concat=False)
        self.bn2 = BatchNorm(hidden_channels)
        
        self.conv3 = GATConv(in_channels, hidden_channels, heads=heads, concat=True)
        self.bn3 = BatchNorm(hidden_channels * heads)  # Adjusted to match the GAT output

        self.conv4 = GATConv(hidden_channels * heads, hidden_channels, heads=heads, concat=False)
        self.bn4 = BatchNorm(hidden_channels)

        # Final Fully Connected Layer for Classification
        self.fc_out = nn.Linear(hidden_channels * 4, num_classes)
        self.fc_type4 = nn.Linear(hidden_channels * 4, 2)    # control vs patient
        self.fc_resp4 = nn.Linear(hidden_channels * 4, 2)    # non-responder vs responder
        self.fc_type2 = nn.Linear(hidden_channels * 2, 2)    # control vs patient
        self.fc_resp2 = nn.Linear(hidden_channels * 2, 2)    # non-responder vs responder

        self.se1 = SqueezeExcitation(hidden_channels* heads)
        self.se2 = SqueezeExcitation(hidden_channels)
        self.se3 = SqueezeExcitation(hidden_channels* heads)
        self.se4 = SqueezeExcitation(hidden_channels)
        pooling_ratio=0.8
         # Graph Pyramid Pooling (TopKPooling)
        self.poolk = TopKPooling(hidden_channels, min_score=0.01, ratio=pooling_ratio)
        self.poolsag1 = SAGPooling(hidden_channels, ratio=0.5)
        self.poolsag2 = SAGPooling(hidden_channels, ratio=0.5)
        self.poolsas = ASAPooling(hidden_channels, ratio=0.5)
        
        self.conv_pos = GCNConv(in_channels, hidden_channels)
        self.conv_neg = GCNConv(in_channels, hidden_channels)
        # then fuse and do global pool → classifier
        self.linN = torch.nn.Linear(hidden_channels * 2, out_channels)
  
    def forward(self, dynamic_graphs):
        node_embeddings_n = []
        node_embeddings_p = []
        batch_indices_n = []
        batch_indices_p = []
        window_embeds = []
        for data in dynamic_graphs:
            # data = dynamic_graphs[t]
            x0, edge_index,edge_attr = data.x, data.edge_index, data.edge_attr
            batch = data.batch
            E_idx = data.edge_index      # [2, E]
            E_attr = data.edge_attr      # [E]

            # 1) split positive / negative
            pos_mask = E_attr > 0
            neg_mask = E_attr < 0

            ei_pos = E_idx[:, pos_mask]
            w_pos  = E_attr[pos_mask]
            # Positive stream
            # ei_pos, w_pos = sparsify_proportional(ei_pos, w_pos, prop=0.1)
            # now feed the *new* edge_attr=w_pos
            x_pos = F.relu(self.bn1(self.conv1(x0, ei_pos)))
            x_pos = self.se1(x_pos)
            x_pos = F.relu(self.bn2(self.conv2(x_pos, ei_pos)))
            x_pos, ei_pos_p, w_pos_p, batch_pos, perm_pos, _ = self.poolsag1(
                    x_pos,
                    ei_pos,
                    edge_attr=w_pos,
                    batch=batch
                )
            x_pos = F.dropout(x_pos, p=self.dropout, training=self.training)
            if neg_mask.any():
                ei_neg = E_idx[:, neg_mask]
                w_neg  = -E_attr[neg_mask]
                # Negative stream
                # ei_neg, w_neg = sparsify_proportional(ei_neg, w_neg, prop=0.1)
                x_neg = F.relu(self.bn3(self.conv3(x0, ei_neg)))
                x_neg = self.se3(x_neg)
                x_neg = F.relu(self.bn4(self.conv4(x_neg, ei_neg)))
                x_neg, ei_neg_p, w_neg_p, batch_neg, perm_neg, _ = self.poolsag2(
                    x_neg,
                    ei_neg,
                    edge_attr=w_neg,
                    batch=batch
                )
                x_neg = F.dropout(x_neg, p=self.dropout, training=self.training)
                node_embeddings_n.append(x_neg)
                batch_indices_n.append(batch_neg)
                node_embeddings_p.append(x_pos)
                batch_indices_p.append(batch_pos)
            else:
                node_embeddings_p.append(x_pos)
                batch_indices_p.append(batch_pos)
            
        
        batch_indices_p = torch.cat(batch_indices_p, dim=0)
        node_embeddings_p = torch.cat(node_embeddings_p, dim=0)
        pooled_mean_p = global_mean_pool(node_embeddings_p, batch_indices_p)
        pooled_max_p = global_max_pool(node_embeddings_p, batch_indices_p)
        
        if neg_mask.any():
            batch_indices_n = torch.cat(batch_indices_n, dim=0)
            node_embeddings_n = torch.cat(node_embeddings_n, dim=0)
            pooled_mean_n = global_mean_pool(node_embeddings_n, batch_indices_n)
            pooled_max_n = global_max_pool(node_embeddings_n, batch_indices_n)  
            out1 = torch.cat([pooled_mean_p, pooled_max_p,pooled_mean_n, pooled_max_n], dim=-1)
            type_logits = self.fc_type4(out1)    # [batch,2]
            resp_logits = self.fc_resp4(out1)    # [batch,2]
        else:
            out1 = torch.cat([pooled_mean_p, pooled_max_p], dim=-1)
            type_logits = self.fc_type2(out1)    # [batch,2]
            resp_logits = self.fc_resp2(out1)    # [batch,2]
        return type_logits,resp_logits, node_embeddings_p, node_embeddings_n, out1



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




import torch
import torch.nn.functional as F
from captum.attr import IntegratedGradients
from torch_geometric.data import Data

def compute_ig_node_importance(
    model,
    dynamic_graphs,
    target_class: int = 1,
    device: str = "cpu",
    n_steps: int = 50
):
    """
    Args:
      model: your MyGNN instance, already .to(device) and in eval() mode
      dynamic_graphs: list of torch_geometric.data.Data, one per window
      target_class: which class index in your final softmax to explain
      device: "cuda" or "cpu"
      n_steps: number of IG integration steps

    Returns:
      global_imp: numpy array, shape [R], the IG‐based importance per node
    """
    model.eval()

    # 1) define a forward‐function that Captum can call:
    def forward_fn(x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor):
        # x: [1, R, F]   (we’ll unsqueeze in the loop)
        # edge_index: [2, E], edge_attr: [E,]
        # build a Data and run your model on a single‐window list
        data = Data(
            x = x.squeeze(0),            # back to [R, F]
            edge_index = edge_index,
            edge_attr  = edge_attr
        ).to(device)
        out, _ = model([data])         # out shape [1, num_classes]
        # return the logit for our target class
        return out[:, target_class]

    # 2) initialize IG
    ig = IntegratedGradients(forward_fn)

    # 3) accumulate per‐window attributions
    all_node_attrs = []

    for data in dynamic_graphs:
        # prepare tensors
        x = data.x.to(device)                    # [R, F]
        edge_index = data.edge_index.to(device)
        edge_attr  = data.edge_attr.to(device)

        # Captum expects a batch dim: [1, R, F]
        x_in = x.unsqueeze(0)

        # baseline is zero‐features
        baseline = torch.zeros_like(x_in)

        # run IG
        attributions, delta = ig.attribute(
            inputs = (x_in, edge_index, edge_attr),
            baselines = (baseline, edge_index, edge_attr),
            target = target_class,
            n_steps = n_steps,
            return_convergence_delta = True
        )

        # attributions[0] corresponds to x’s gradient attributions: shape [1,R,F]
        # squeeze batch and sum absolute values over feature‐dim to get [R]
        node_attr = torch.sum(attributions[0].abs(), dim=1)  # [R]
        all_node_attrs.append(node_attr.cpu())

    # 4) stack and average across windows → [num_windows, R] → mean → [R]
    stacked = torch.stack(all_node_attrs, dim=0)
    global_imp = stacked.mean(dim=0).numpy()

    return global_imp

