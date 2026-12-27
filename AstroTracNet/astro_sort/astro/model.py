import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import TransformerEncoder, TransformerEncoderLayer


class AstronautPartTransformer(nn.Module):
    """Astronaut-Part Transformer ReID encoder (Section V-A, Eqs. (13)-(14), Fig. 6, Table IV).

    Architecture:
      1. Lightweight CNN stem: 128x64 RGB crop -> base feature map F in R^{B x C x 32 x 16} (C = d = 128).
      2. Part Locator Network (PLN): 3x3 Conv-BN-ReLU + 1x1 projection + spatial softmax
         -> K normalized posture-adaptive part attention maps {A_1, ..., A_K} (default K = 3).
      3. Spatial attention pooling (Eq. (13)): p_r = sum_{u,v} A_r(u, v) * F_{:, u, v} in R^C.
      4. Parallel lightweight Transformer encoders (depth=2, heads=4, d=128):
         - Global encoder T_glob over flattened spatial tokens of F -> f_glob in R^d.
         - K part encoders T_part^{(r)} refining the pooled part token p_r over attention-weighted
           spatial tokens -> {f_1, ..., f_K}, f_r in R^d.
      5. Learned linear fusion W_f and l2 normalization with eps=1e-8 (Eq. (14)):
         a = W_f [f_glob || f_1 || ... || f_K] / (||W_f [f_glob || f_1 || ... || f_K]||_2 + eps).
    """

    def __init__(
        self,
        img_size=(128, 64),
        embed_dim=128,
        num_parts=3,
        depth=2,
        num_heads=4,
        out_embed_dim=None,
        num_classes=751,
        reid=False,
        eps=1e-8,
    ):
        super().__init__()
        self.img_size = img_size
        self.embed_dim = embed_dim
        self.num_parts = num_parts
        self.out_embed_dim = out_embed_dim if out_embed_dim is not None else embed_dim * (num_parts + 1)
        self.reid = reid
        self.eps = eps

        # Lightweight CNN stem: (B, 3, 128, 64) -> (B, C, 32, 16)
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, 3, 1, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            nn.MaxPool2d(2, 2),  # 64 x 64 x 32

            nn.Conv2d(64, 128, 3, 1, 1),
            nn.BatchNorm2d(128),
            nn.ReLU(True),
            nn.MaxPool2d(2, 2),  # 128 x 32 x 16

            nn.Conv2d(128, embed_dim, 3, 1, 1),
            nn.BatchNorm2d(embed_dim),
            nn.ReLU(True),       # embed_dim x 32 x 16
        )

        # Part Locator Network (PLN): predicts K posture-adaptive spatial attention maps
        self.part_locator = nn.Sequential(
            nn.Conv2d(embed_dim, embed_dim, 3, 1, 1),
            nn.BatchNorm2d(embed_dim),
            nn.ReLU(True),
            nn.Conv2d(embed_dim, num_parts, 1),
        )

        # K parallel lightweight part Transformer encoders (depth=2, heads=4, d=128)
        self.part_transformers = nn.ModuleList()
        for _ in range(num_parts):
            encoder_layer = TransformerEncoderLayer(
                d_model=embed_dim,
                nhead=num_heads,
                dim_feedforward=embed_dim * 4,
                batch_first=True,
            )
            self.part_transformers.append(
                TransformerEncoder(encoder_layer, num_layers=depth)
            )

        # Lightweight global Transformer encoder (depth=2, heads=4, d=128)
        global_layer = TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            batch_first=True,
        )
        self.global_transformer = TransformerEncoder(global_layer, num_layers=depth)

        # Eq. (14): learned linear fusion matrix W_f in R^{d_emb x (K+1)d}
        self.fusion_proj = nn.Linear(embed_dim * (num_parts + 1), self.out_embed_dim)

        # Classification heads for supervised ReID training (Market-1501)
        self.part_classifiers = nn.ModuleList([
            nn.Linear(embed_dim, num_classes) for _ in range(num_parts)
        ])
        self.global_classifier = nn.Linear(embed_dim, num_classes)
        self.fusion = nn.Linear(self.out_embed_dim, num_classes)

        self.dropout = nn.Dropout(0.3)

    def _compute_part_attention(self, feat):
        """Compute spatial softmax attention maps {A_1, ..., A_K} summing to 1 over (H_f, W_f)."""
        b, _, h_f, w_f = feat.shape
        logits = self.part_locator(feat)  # (B, K, H_f, W_f)
        att = torch.softmax(logits.view(b, self.num_parts, -1), dim=2)
        return att.view(b, self.num_parts, h_f, w_f)

    def forward(self, x):
        # 1. Lightweight CNN stem -> F in R^{B x C x H_f x W_f}
        feat = self.features(x)

        # 2. Part Locator Network -> {A_1, ..., A_K}
        part_attention = self._compute_part_attention(feat)

        # 3. Spatial attention pooling (Eq. (13)) & parallel part Transformer refinement
        part_features = []
        for r in range(self.num_parts):
            att_r = part_attention[:, r : r + 1, :, :]  # (B, 1, H_f, W_f)
            weighted_feat = feat * att_r                # (B, C, H_f, W_f)

            # Eq. (13): p_r = sum_{u,v} A_r(u, v) * F_{:, u, v} in R^{B x C}
            p_r = weighted_feat.sum(dim=(2, 3))

            # Prepend pooled part descriptor p_r to attention-weighted spatial tokens for refinement
            spatial_tokens = weighted_feat.flatten(2).transpose(1, 2)  # (B, H_f*W_f, C)
            part_tokens = torch.cat([p_r.unsqueeze(1), spatial_tokens], dim=1)
            refined_tokens = self.part_transformers[r](part_tokens)
            f_r = self.dropout(refined_tokens[:, 0])    # (B, d)
            part_features.append(f_r)

        # 4. Global Transformer encoder over flattened tokens of F -> f_glob in R^{B x d}
        global_tokens = feat.flatten(2).transpose(1, 2)  # (B, H_f*W_f, C)
        global_tokens = self.global_transformer(global_tokens)
        f_glob = global_tokens.mean(dim=1)               # (B, d)

        # 5. Learned local-global fusion W_f (Eq. (14)): [f_glob || f_1 || ... || f_K]
        concat_features = torch.cat([f_glob] + part_features, dim=1)  # (B, (K+1)*d)
        fused_embedding = self.fusion_proj(concat_features)           # (B, d_emb)

        if self.reid:
            # Eq. (14): l2-normalized ReID descriptor with eps = 1e-8 stability term
            norm = fused_embedding.norm(p=2, dim=1, keepdim=True) + self.eps
            return fused_embedding / norm

        # Multi-task classification outputs during training
        part_preds = [clf(f_r) for clf, f_r in zip(self.part_classifiers, part_features)]
        global_pred = self.global_classifier(f_glob)
        fusion_pred = self.fusion(fused_embedding)

        if self.training:
            return part_preds + [global_pred, fusion_pred]
        return fusion_pred

    def visualize_attention(self, x):
        """Return input tensor and upsampled spatial part attention maps for visualization."""
        feat = self.features(x)
        part_attention = self._compute_part_attention(feat)
        attention_maps = [
            F.interpolate(
                part_attention[:, r : r + 1, :, :],
                size=(x.size(2), x.size(3)),
                mode='bilinear',
                align_corners=False,
            )
            for r in range(self.num_parts)
        ]
        return x, attention_maps


# Backward-compatible alias
PartBasedTransformer = AstronautPartTransformer
