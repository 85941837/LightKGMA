# Import necessary libraries
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from recbole.model.init import xavier_uniform_initialization
from recbole.model.abstract_recommender import KnowledgeRecommender, GeneralRecommender
from recbole.model.layers import TransformerEncoder
from torch.nn import MultiheadAttention
from recbole.model.init import xavier_normal_initialization
from recbole.model.loss import BPRLoss, EmbLoss
from recbole.utils import InputType
from recbole.model.layers import SparseDropout
from collections import defaultdict
import math
import torch_sparse
from mamba_block import MambaBlock

class LightKGSqrec(KnowledgeRecommender):

    input_type = InputType.PAIRWISE

    def __init__(self, config, dataset):
        """
        Initialize the LightKGSqrec model.
        Args:
            config: Configuration object containing model hyperparameters.
            dataset: Dataset object containing user-item and KG data.
        """
        super(LightKGSqrec, self).__init__(config, dataset)


        # Model hyperparameters KG
        self.embedding_size = config["embedding_size"]
        self.layer = config["layer"]  # Number of GCN layers 2
        self.mess_dropout_rate = config["mess_dropout_rate"]  # Dropout rate for message passing
        self.cos_loss = config["cos_loss"]  # Whether to use contrastive loss
        self.beta_i = config["item_loss"]  # Weight for item contrastive loss
        self.beta_u = config["user_loss"]  # Weight for user contrastive loss
        self.temperature = 0.6  # Temperature parameter for contrastive loss
        self.alpha_kg = 1.0 # Temperature parameter for KG

        # Model Sequence
        self.max_seq_length = config["max_seq_length"]
        self.n_heads = config["n_heads"]
        self.alpha_seq = 0.1 # Temperature parameter for sequence


        self.item_embedding = nn.Embedding(self.n_items, self.embedding_size)
        self.mamba = MambaBlock(d_model=self.embedding_size, d_state=32, d_conv=4, expand=2)

        self.fusion_mamba = MambaBlock(d_model=self.embedding_size, d_state=16, d_conv=4, expand=2)

        self.fusion_gate = nn.Linear(2 * self.embedding_size, self.embedding_size)



        self.fusion_attention = MultiheadAttention(

            embed_dim=self.embedding_size,
            num_heads=self.n_heads,
            dropout=config['attn_dropout_prob']
        )
        self.fusion_layer = nn.Linear(2 * self.embedding_size, self.embedding_size)
        self.layer_norm = nn.LayerNorm(self.embedding_size)
        self.dropout = nn.Dropout(config['attn_dropout_prob'])
        # Dropout layer
        self.mess_dropout = nn.Dropout(p=self.mess_dropout_rate)
        self.inter = dataset.inter_matrix(form="coo").astype(np.float32)

        # Embedding layers
        self.user_embedding = nn.Embedding(self.n_users, self.embedding_size)
        self.entity_embedding = nn.Embedding(self.n_entities, self.embedding_size)
        self.relation_embedding = nn.Embedding(2 * self.n_relations - 1, 1)

        # Knowledge graph data
        self.kg_graph = dataset.kg_graph(form="coo", value_field="relation_id")

        # Construct CKG (Collaborative Knowledge Graph)
        self.CKG = self.get_ckg()

        # Degree matrix for normalization
        self.Degree = self.get_degree_matrix()

        # Similarity matrix for contrastive loss
        self.Similarity_matrix = self.get_Similarity_matrix()

        self.sequence_data = self.build_sequences()

        # Initialize weights
        self.apply(xavier_uniform_initialization)

        # Loss functions
        self.mf_loss = BPRLoss()  # Bayesian Personalized Ranking loss
        self.test = False  # Flag for testing mode

        # Store embeddings for testing
        self.all_user_embeddings, self.all_entity_embeddings = self.user_embedding.weight.to(self.device), self.entity_embedding.weight.to(self.device)

    def build_sequences(self):

        user_items = defaultdict(list)
    
        row = self.inter.row
        col = self.inter.col
        n_items = self.n_items
    
        for u, i in zip(row, col):
            if i < n_items:  
                user_items[u].append(i)
    
        item_seq = np.zeros((self.n_users, self.max_seq_length), dtype=np.int32)
        item_seq_len = np.zeros(self.n_users, dtype=np.int32)
    
        for u in range(self.n_users):
            items = user_items.get(u)
            if items:
                seq_len = min(len(items), self.max_seq_length)
                if seq_len > 0:
                    recent_items = np.array(items[-seq_len:], dtype=np.int32)
                    recent_items = np.clip(recent_items, 0, n_items - 1)
                
                    item_seq[u, -seq_len:] = recent_items
                    item_seq_len[u] = seq_len
    
        item_seq_tensor = torch.as_tensor(item_seq, dtype=torch.long, device=self.device)
        item_seq_len_tensor = torch.as_tensor(item_seq_len, dtype=torch.long, device=self.device)
    
        return item_seq_tensor, item_seq_len_tensor



    def get_sequence_embeddings(self, user_ids):
        item_seq, item_seq_len = self.sequence_data
        seq_items = item_seq[user_ids]  # [batch, max_len]
        seq_len = item_seq_len[user_ids]

        seq_items = torch.clamp(seq_items, 0, self.n_items - 1)

        item_emb = self.item_embedding(seq_items)  # [batch, max_len, dim]

        seq_output = self.mamba.forward(item_emb, seq_len)


        if isinstance(seq_output, (list, tuple)):
            seq_output = seq_output[0]  
        else:
            seq_output = seq_output

        if not isinstance(seq_output, torch.Tensor):
            raise ValueError("output must be a tensor.")

        last_idx = (seq_len - 1).clamp(min=0).long()  
        seq_output = seq_output[torch.arange(len(seq_output)), last_idx]  # [batch, dim]

        return seq_output


    def _gnn_propagate(self):

        all_embeddings = self.get_all_embeddings()
        layer_embeddings = [all_embeddings]

        adjacency_indices, adjacency_values = self.get_normal_matrix()
  
        for _ in range(self.layer):
            all_embeddings = torch_sparse.spmm(
                adjacency_indices,
                adjacency_values,
                self.n_entities + self.n_users,
                self.n_entities + self.n_users,
                all_embeddings
            )
            layer_embeddings.append(all_embeddings)

        aggregated_embeddings = torch.stack(layer_embeddings, dim=1).mean(dim=1)
        user_embeddings, entity_embeddings = torch.split(aggregated_embeddings, [self.n_users, self.n_entities])

        return user_embeddings, entity_embeddings

    def fusion_user_representations(self, kg_user_emb, seq_user_emb):
        
        combined_emb = torch.stack([kg_user_emb, seq_user_emb], dim=1)  # [batch, 2, dim]

        fused_emb = self.fusion_mamba(combined_emb)  # [batch, 2, dim]
        fused_emb = fused_emb.mean(dim=1)  # [batch, dim]

        gate_input = torch.cat([kg_user_emb, fused_emb], dim=-1)
        gate = torch.sigmoid(self.fusion_gate(gate_input))
        final_emb = gate * kg_user_emb + (1 - gate) * fused_emb

        final_emb = self.layer_norm(final_emb)
        final_emb = self.dropout(final_emb)

        return final_emb


    def get_ckg(self):

        kg_head = self.kg_graph.row  
        kg_tail = self.kg_graph.col
        kg_relation = self.kg_graph.data

        kg_relation_reversed = kg_relation + (self.n_relations - 2)

        kg_head_bidirectional = np.concatenate((kg_head, kg_tail))
        kg_tail_bidirectional = np.concatenate((kg_tail, kg_head))
        kg_relation_bidirectional = np.concatenate((kg_relation, kg_relation_reversed))

        inter_head = self.inter.row
        inter_tail = self.inter.col

        inter_relation = np.array([(self.n_relations - 2) * 2 + 1] * len(inter_head))
        inter_relation_reversed = np.array([(self.n_relations - 2) * 2 + 2] * len(inter_head))

        all_head = torch.tensor(np.concatenate((
            inter_head,  # Users
            inter_tail + self.n_users,  # Items (shifted by number of users)
            kg_head_bidirectional + self.n_users  # KG entities (shifted by number of users)
        )))

        all_tail = torch.tensor(np.concatenate((
            inter_tail + self.n_users,  # Items (shifted by number of users)
            inter_head,  # Users
            kg_tail_bidirectional + self.n_users  # KG entities (shifted by number of users)
        )))

        all_relation = torch.tensor(np.concatenate((
            inter_relation,  # User->item relations
            inter_relation_reversed,  # Item->user relations
            kg_relation_bidirectional  # KG relations
        )))

        ckg_size = torch.Size([self.n_entities + self.n_users, self.n_entities + self.n_users])

        ckg_sparse_tensor = torch.sparse_coo_tensor(
            torch.stack([all_head, all_tail]),  # Indices for head and tail entities
            all_relation,  # Relation values
            size=ckg_size  # Size of the tensor
        )

        return ckg_sparse_tensor.to(self.device)


    def get_degree_matrix(self):

        inter_user = torch.tensor(self.inter.row)
        inter_item = torch.tensor(self.inter.col)
        data = torch.tensor([1] * len(inter_item))

        inter_sparse = torch.sparse_coo_tensor(
            torch.stack([inter_user, inter_item]),  # Indices for sparse tensor
            data,  # Values for sparse tensor
            size=torch.Size([self.n_users, self.n_items])  # Size of the sparse tensor
        )

        user_degree = torch.sparse.sum(inter_sparse, dim=1).to_dense()  # Sum over rows
        item_degree_inter = torch.sparse.sum(inter_sparse, dim=0).to_dense()  # Sum over columns

        kg_head = self.kg_graph.row  # Head entities in KG
        kg_tail = self.kg_graph.col  # Tail entities in KG

        kg_head_bidirectional = np.concatenate((kg_head, kg_tail))  # Combine head and tail
        kg_tail_bidirectional = np.concatenate((kg_tail, kg_head))  # Combine tail and head

        edges = list(zip(kg_head_bidirectional, kg_tail_bidirectional))  # Pair head and tail
        edges = list(set(edges))  # Remove duplicates

        head_indices = torch.tensor([x[0] for x in edges])  # Head indices of edges
        tail_indices = torch.tensor([x[1] for x in edges])  # Tail indices of edges
        edge_data = torch.tensor([1] * len(head_indices))  # All edges have a value of 1

        kg_sparse = torch.sparse_coo_tensor(
            torch.stack([head_indices, tail_indices]),  # Indices for sparse tensor
            edge_data  # Values for sparse tensor
        )

        entity_degree = torch.sparse.sum(kg_sparse, dim=1).to_dense()  # Sum over rows

        item_degree_kg = entity_degree[:self.n_items]
        item_degree_total = item_degree_inter + item_degree_kg

        degree_matrix = torch.cat((user_degree, item_degree_total))  # Users and items
        degree_matrix = torch.cat((degree_matrix, entity_degree[self.n_items:]))  # Remaining entities

        degree_matrix = 1 / torch.sqrt(degree_matrix)  # Normalize by 1/sqrt(degree)
        degree_matrix = torch.where(torch.isinf(degree_matrix), torch.tensor(0.0), degree_matrix)

        return degree_matrix.to(self.device)

    def get_Similarity_matrix(self):


        ckg_indices = self.CKG.coalesce().indices()  

        user_item_mask = (ckg_indices[0] < self.n_users + self.n_items + 1) & (
                    ckg_indices[1] < self.n_users + self.n_items + 1)
        filtered_indices = ckg_indices[:, user_item_mask]

        interaction_values = torch.ones(filtered_indices.shape[1], device=self.device)
        interaction_matrix = torch.sparse_coo_tensor(filtered_indices, interaction_values, dtype=torch.float16)

        similarity_matrix = torch.sparse.mm(interaction_matrix, interaction_matrix)

        similarity_matrix = similarity_matrix + interaction_matrix
        similarity_matrix = similarity_matrix.coalesce()  # Remove duplicates

        similarity_indices = similarity_matrix.indices()
        similarity_values = similarity_matrix.values()

        degree_product = self.Degree[similarity_indices][0] * self.Degree[similarity_indices][1]
        normalized_values = -similarity_values * degree_product

        final_similarity_matrix = torch.sparse_coo_tensor(
            similarity_indices,
            normalized_values,
            size=[self.n_users + self.n_items + 1, self.n_users + self.n_items + 1]
        )

        return final_similarity_matrix

    def get_normal_matrix(self):

        relation_values = self.CKG._values()

        relation_embeddings = self.relation_embedding(relation_values).view(-1)

        edge_indices = self.CKG._indices()

        degree_normalization = self.Degree[edge_indices][0] * self.Degree[edge_indices][1]

        normalized_values = relation_embeddings * degree_normalization

        return edge_indices, normalized_values

    def get_all_embeddings(self):

        user_embeddings = self.user_embedding.weight  # Embeddings for users
        entity_embeddings = self.entity_embedding.weight  # Embeddings for entities

        if self.mess_dropout_rate > 0.0 and not self.test:
            entity_embeddings = self.mess_dropout(entity_embeddings)  # Apply dropout to entity embeddings
            user_embeddings = self.mess_dropout(user_embeddings)  # Apply dropout to user embeddings

        all_embeddings = torch.cat([user_embeddings, entity_embeddings], dim=0)

        return all_embeddings

    def forward(self):

        user_emb, entity_emb = self._gnn_propagate()

        all_user_ids = torch.arange(self.n_users, device=self.device)
        seq_user_emb = self.get_sequence_embeddings(all_user_ids)

        user_emb = self.fusion_user_representations(user_emb, seq_user_emb)

        return user_emb, entity_emb


    def _get_rec_embedding(self, user, pos_item, neg_item):

        user_e = self.user_embedding(user)
        pos_item_e = self.entity_embedding(pos_item)
        neg_item_e = self.entity_embedding(neg_item)
        return user_e, pos_item_e, neg_item_e

    def get_user_similarity(self, node):

        sim = self.Similarity_matrix.index_select(0, index=node)
        sim = sim.transpose(0, 1)
        sim = sim.index_select(0, index=node).to_dense()
        sim = 1 + sim
        return sim

    def get_user_loss(self, node, embedding):

        sim = self.get_user_similarity(node)
        normal_embedding = F.normalize(embedding, p=2, dim=1)
        degree = self.Degree[node]
        matrix = degree.view(-1, 1) @ degree.view(1, -1)
        matrix = 1 - matrix
        loss = torch.sum(matrix * torch.exp((normal_embedding @ normal_embedding.T) * sim / self.temperature))
        return loss

    def get_item_similarity(self, pos_item, neg_item):

        sim = self.Similarity_matrix.index_select(0, index=pos_item)
        sim = sim.transpose(0, 1)
        sim = sim.index_select(0, index=neg_item).to_dense()
        sim = sim.transpose(0, 1)
        sim = 1 + sim
        return sim

    def get_item_loss(self, pos_item, pos_e, neg_item, neg_e):

        sim = self.get_item_similarity(pos_item, neg_item)
        normal_pos_embedding = F.normalize(pos_e, p=2, dim=1)
        normal_neg_embedding = F.normalize(neg_e, p=2, dim=1)
        pos_degree = self.Degree[pos_item]
        neg_degree = self.Degree[neg_item]
        matrix = pos_degree.view(-1, 1) @ neg_degree.view(1, -1)
        matrix = 1 - matrix
        loss = torch.sum(matrix * torch.exp((normal_pos_embedding @ normal_neg_embedding.T) * sim / self.temperature))
        return loss

    def sequence_reconstruction_loss(self, user_ids, item_embeddings):

        item_seq, seq_len = self.sequence_data
        seq_items = item_seq[user_ids]
        seq_len = seq_len[user_ids]

        seq_items = torch.clamp(seq_items, 0, self.n_items - 1)

        seq_emb = self.item_embedding(seq_items)

        item_emb = item_embeddings[:self.n_items]  # [n_items, emb_dim]

        scores = torch.matmul(seq_emb, item_emb.transpose(0, 1))

        batch_size = len(user_ids)
        expected_elements = batch_size * self.max_seq_length * self.n_items
        assert scores.numel() == expected_elements, \
            f"Shape mismatch: scores has {scores.numel()} elements, but expected {expected_elements}"

        scores = scores.reshape(-1, self.n_items)

        targets = seq_items.roll(-1, dims=1)  
        mask = (torch.arange(self.max_seq_length, device=self.device).expand(batch_size, self.max_seq_length)
                < seq_len.unsqueeze(1))
        targets[~mask] = -100  

        loss = F.cross_entropy(
            scores,
            targets.reshape(-1),
            ignore_index=-100,
            reduction='mean'
        )
        return loss


    def calculate_loss(self, interaction):


        self.test = False

        user_ids = interaction[self.USER_ID]
        pos_item_ids = interaction[self.ITEM_ID]
        neg_item_ids = interaction[self.NEG_ITEM_ID]

        user_embeddings, item_embeddings = self.forward()
        self.all_user_embeddings, self.all_entity_embeddings = user_embeddings, item_embeddings

        pos_scores = (user_embeddings[user_ids] * item_embeddings[pos_item_ids]).sum(dim=1)
        neg_scores = (user_embeddings[user_ids] * item_embeddings[neg_item_ids]).sum(dim=1)

        bpr_loss = self.mf_loss(pos_scores, neg_scores)

        seq_loss = self.sequence_reconstruction_loss(user_ids, item_embeddings)

        kg_loss = 0.0
        if hasattr(self, 'cos_loss') and self.cos_loss:
            user_emb_0 = self.user_embedding(user_ids)
            pos_item_emb_0 = self.entity_embedding(pos_item_ids)
            neg_item_emb_0 = self.entity_embedding(neg_item_ids)

            user_cl_loss = self.get_user_loss(user_ids, user_emb_0)
            item_cl_loss = self.get_item_loss(
                pos_item_ids + self.n_users, pos_item_emb_0,
                neg_item_ids + self.n_users, neg_item_emb_0
            )
            kg_loss = self.beta_u * user_cl_loss + self.beta_i * item_cl_loss


        total_loss = bpr_loss + self.alpha_seq * seq_loss + self.alpha_kg * kg_loss

        return total_loss

    def predict(self, interaction):

        user = interaction[self.USER_ID]
        item = interaction[self.ITEM_ID]
        if self.test == False:
            self.test = True
            user_embeddings, item_embeddings = self.forward()

            self.all_user_embeddings, self.all_entity_embeddings = user_embeddings, item_embeddings
            

        user_emb = self.all_user_embeddings[user] 
        item_emb = self.all_entity_embeddings[item]
        scores = torch.mul(user_emb, item_emb).sum(dim=1)

        return scores

    def full_sort_predict(self, interaction):
        user = interaction[self.USER_ID]
        if self.test == False:
            self.test = True
            self.all_user_embeddings, self.all_entity_embeddings = self.forward()
        u_embeddings = self.all_user_embeddings[user]
        i_embeddings = self.all_entity_embeddings[: self.n_items]
        scores = torch.matmul(u_embeddings, i_embeddings.transpose(0, 1))
        return scores.view(-1)