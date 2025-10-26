import torch
import torch.nn as nn
import timm
import torch.nn.functional as F
from torch.cuda.amp import GradScaler, autocast


class DynamicProcessor(nn.Module):
    def __init__(self, num_sequences, embed_dim, num_heads, num_temp_layers):
        super().__init__()
        self.vit = timm.create_model('vit_base_patch16_224', pretrained=True, in_chans=1)
        self.temporal_transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=embed_dim,
                nhead=num_heads,
                dim_feedforward=4 * embed_dim,
                batch_first=True
            ),
            num_layers=num_temp_layers
        )
        self.cls_token_temporal = nn.Parameter(torch.randn(1, 1, embed_dim))

    def forward(self, sequences):
        B = sequences[0].size(0)
        P_list = [self.vit.forward_features(seq)[:, 1:, :] for seq in sequences]  # each (B, N, D)
        P = torch.stack(P_list, dim=2)  # (B, N, T, D)
        N = P.size(1)
        T = len(sequences)
        P_reshaped = P.view(B * N, T, -1)  # (B*N, T, D)
        cls_token = self.cls_token_temporal.expand(B * N, -1, -1)  # (B*N, 1, D)
        seq = torch.cat([cls_token, P_reshaped], dim=1)  # (B*N, T+1, D)
        out = self.temporal_transformer(seq)  # (B*N, T+1, D)
        P_fused = out[:, 0, :].view(B, N, -1)  # (B, N, D)
        return P_fused


class StaticProcessor(nn.Module):
    def __init__(self, num_channels):
        super().__init__()
        self.vit = timm.create_model('vit_base_patch16_224', pretrained=True, in_chans=num_channels)

    def forward(self, x):
        return self.vit.forward_features(x)[:, 1:, :]  # (B, N, D), exclude CLS token


class UncertaintyHead(nn.Module):
    def __init__(self, embed_dim):
        super().__init__()
        self.uncertainty_fc = nn.Linear(embed_dim, 1)  # Linear layer to output uncertainty

    def forward(self, x):
        return self.uncertainty_fc(x).squeeze(-1)  # output uncertainty scalar

class MultiSequenceViT(nn.Module):
    def __init__(self, num_classes=6, embed_dim=768, num_heads=8, num_temp_layers=4):
        super().__init__()
        self.dynamic_d = DynamicProcessor(
            num_sequences=6, embed_dim=embed_dim, num_heads=num_heads, num_temp_layers=num_temp_layers
        )
        self.dynamic_f = DynamicProcessor(
            num_sequences=5, embed_dim=embed_dim, num_heads=num_heads, num_temp_layers=num_temp_layers
        )
        self.anatomical = StaticProcessor(num_channels=2)
        self.functional = StaticProcessor(num_channels=2)
        self.cls_token_birads = nn.Parameter(torch.randn(1, 1, embed_dim))
        self.cross_fuse3 = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.classifier = nn.Linear(embed_dim, num_classes)
        self.uncertainty_head = nn.Linear(embed_dim, 1)  # For uncertainty prediction

    def forward(self, d0, d1, d2, d3, d4, d5, f1, f2, f3, f4, f5, t1, t2, adc, diff):
        # Process dynamic sequences (time-series data)
        d_sequences = [d0, d1, d2, d3, d4, d5]
        f_sequences = [f1, f2, f3, f4, f5]
        anatomical_sequences = [t1, t2]
        functional_sequences = [adc, diff]

        P_D = self.dynamic_d(d_sequences)  # (B, N, D)
        P_F = self.dynamic_f(f_sequences)  # (B, N, D)
        anatomical_input = torch.cat(anatomical_sequences, dim=1)  # (B, 2, H, W)
        P_A = self.anatomical(anatomical_input)  # (B, N, D)
        functional_input = torch.cat(functional_sequences, dim=1)  # (B, 2, H, W)
        P_func = self.functional(functional_input)  # (B, N, D)

        P_all = torch.cat([P_D, P_F, P_A, P_func], dim=1)  # (B, 4*N, D)
        B = P_all.size(0)
        
        # Cross-attention fusion of modalities
        cls_birads = self.cls_token_birads.expand(B, -1, -1)  # (B, 1, D)
        attended, _ = self.cross_fuse3(cls_birads, P_all, P_all)  # (B, 1, D)
        
        birads_pred = self.classifier(attended.squeeze(1))  # (B, num_classes)
        
        # Uncertainty estimation
        uncertainty = self.uncertainty_head(attended.squeeze(1))  # (B, 1)

        return birads_pred, uncertainty
