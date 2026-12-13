"""Training-only heads that make the merged vision tokens carry location: a cross-attention captioner that
decodes text from them and a linear head that reads each interior token's grid coordinates."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class AuxiliaryLocCaDecoder(nn.Module):
    """Two-layer cross-attention captioner over the merged tokens, with its output tied to the frozen text
    embedding matrix so that it adds no vocabulary parameters. Captions hold at most 129 tokens."""

    def __init__(self, vis_dim: int, text_embed_weight: torch.Tensor, d_model: int = 512, nhead: int = 8) -> None:
        super().__init__()
        txt_dim = text_embed_weight.shape[1]
        self.vis_in = nn.Sequential(nn.LayerNorm(vis_dim), nn.Linear(vis_dim, d_model))
        self.tok_in = nn.Linear(txt_dim, d_model)
        self.pos_emb = nn.Embedding(128, d_model)
        layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 4, dropout=0.1, activation="gelu", batch_first=True
        )
        self.decoder = nn.TransformerDecoder(layer, num_layers=2)
        self.out_norm = nn.LayerNorm(d_model)
        self.out_to_txt = nn.Linear(d_model, txt_dim, bias=False)
        self.register_buffer("frozen_tok_emb", text_embed_weight.detach().clone().to(torch.bfloat16), persistent=False)

    def forward(
        self, merged_tokens: torch.Tensor, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        """Return the next-token cross-entropy of ``input_ids`` decoded from ``merged_tokens``.

        A batch with no attended target is a zero that stays connected to ``merged_tokens``.
        """
        seq_len = input_ids.shape[1]
        if seq_len < 3:
            return merged_tokens.float().sum() * 0.0
        inputs = input_ids[:, :-1]
        targets = input_ids[:, 1:]

        with torch.no_grad():
            token_embeds = F.embedding(inputs, self.frozen_tok_emb).float()
        positions = torch.arange(seq_len - 1, device=input_ids.device).unsqueeze(0)
        queries = self.tok_in(token_embeds) + self.pos_emb(positions)
        memory = self.vis_in(merged_tokens.float())

        causal_mask = nn.Transformer.generate_square_subsequent_mask(seq_len - 1, device=input_ids.device)
        decoded = self.out_to_txt(self.out_norm(self.decoder(queries, memory, tgt_mask=causal_mask)))

        # Token id 0 is never a target.
        valid = attention_mask[:, 1:].bool() & (targets != 0)
        if not valid.any():
            return merged_tokens.float().sum() * 0.0
        logits = F.linear(decoded[valid], self.frozen_tok_emb.float())
        return F.cross_entropy(logits, targets[valid])


class InteriorCoordinateHead(nn.Module):
    """Linear head that regresses the (row, column) of every merged token off the grid's border, in [-1, 1]."""

    def __init__(self, vis_dim: int) -> None:
        super().__init__()
        self.head = nn.Linear(vis_dim, 2)

    def forward(self, merged_tokens: torch.Tensor, grid_h: int, grid_w: int) -> torch.Tensor:
        """Return the smooth-L1 loss between the predicted and the true coordinates of the interior tokens."""
        batch = merged_tokens.shape[0]
        device = merged_tokens.device
        grid = merged_tokens.float().reshape(batch, grid_h, grid_w, -1)
        predicted = self.head(grid[:, 1 : grid_h - 1, 1 : grid_w - 1, :])
        rows = torch.linspace(-1.0, 1.0, grid_h - 2, device=device).view(1, grid_h - 2, 1)
        cols = torch.linspace(-1.0, 1.0, grid_w - 2, device=device).view(1, 1, grid_w - 2)
        target = torch.stack(
            [rows.expand(batch, grid_h - 2, grid_w - 2), cols.expand(batch, grid_h - 2, grid_w - 2)], dim=-1
        )
        return F.smooth_l1_loss(predicted, target)
