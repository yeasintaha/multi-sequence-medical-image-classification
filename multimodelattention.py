import torch
import torch.nn as nn
import timm

# class ViTBackbone(nn.Module):
#     def __init__(self, in_chans):
#         super().__init__()
#         self.vit = timm.create_model('vit_base_patch16_224', pretrained=True, in_chans=in_chans)

#     def forward(self, x):
#         return self.vit.forward_features(x)[:, 1:, :]  # Exclude CLS token

class ViTBackbone(nn.Module):
    def __init__(self, in_chans):
        super().__init__()
        self.swin = timm.create_model('swin_base_patch4_window7_224', pretrained=True, in_chans=in_chans)

    def forward(self, x):
        return self.swin.forward_features(x)  

class ModalityAttentionFusion(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.query_token = nn.Parameter(torch.randn(1, 1, embed_dim))

    def forward(self, modality_tokens):
        B = modality_tokens[0].size(0)
        all_tokens = torch.cat(modality_tokens, dim=1)  # (B, total_tokens, D)
        query = self.query_token.expand(B, -1, -1)  # (B, 1, D)
        fused, _ = self.attn(query, all_tokens, all_tokens)  # (B, 1, D)
        return fused.squeeze(1)

class ConfidenceGate(nn.Module):
    def __init__(self, embed_dim, num_branches):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(embed_dim, num_branches),
            nn.Sigmoid()
        )

    def forward(self, branch_feats):
        stacked = torch.stack(branch_feats, dim=1)  # (B, num_branches, D)
        mean_feats = torch.mean(stacked, dim=1)      # (B, D)
        gates = self.gate(mean_feats)                # (B, num_branches)
        gated = gates.unsqueeze(-1) * stacked        # (B, num_branches, D)
        fused = gated.sum(dim=1)                     # (B, D)
        return fused

class MultiSequenceViTAdvanced(nn.Module):
    def __init__(self, num_classes=6, embed_dim=1024, num_heads=8): # for ViT use embed_dim = 768, for Swin use embed_dim = 1024
        super().__init__()
        self.dynamic_d = ViTBackbone(1)
        self.dynamic_f = ViTBackbone(1)
        self.anatomical = ViTBackbone(2)
        self.functional = ViTBackbone(2)

        self.attn_d = ModalityAttentionFusion(embed_dim, num_heads)
        self.attn_f = ModalityAttentionFusion(embed_dim, num_heads)
        self.attn_a = ModalityAttentionFusion(embed_dim, num_heads)
        self.attn_func = ModalityAttentionFusion(embed_dim, num_heads)

        self.conf_gate = ConfidenceGate(embed_dim, 4)

        self.classifier = nn.Linear(embed_dim, num_classes)
        self.uncertainty_mean = nn.Linear(embed_dim, 1)
        self.uncertainty_log_var = nn.Linear(embed_dim, 1)

    def forward(self, d0, d1, d2, d3, d4, d5,
                      f1, f2, f3, f4, f5,
                      t1, t2, adc, dif):
        # Process dynamic DCE
        d_tokens = [self.dynamic_d(d) for d in [d0, d1, d2, d3, d4, d5]]
        P_D = self.attn_d(d_tokens)  # (B, D)

        # Process dynamic F
        f_tokens = [self.dynamic_f(f) for f in [f1, f2, f3, f4, f5]]
        P_F = self.attn_f(f_tokens)  # (B, D)

        # Process anatomical (T1, T2)
        anat_input = torch.cat([t1, t2], dim=1)  # (B, 2, H, W)
        P_A = self.attn_a([self.anatomical(anat_input)])

        # Process functional (ADC, Diff)
        func_input = torch.cat([adc, dif], dim=1)  # (B, 2, H, W)
        P_func = self.attn_func([self.functional(func_input)])

        # Confidence-weighted fusion
        fused = self.conf_gate([P_D, P_F, P_A, P_func])  # (B, D)

        # Classification
        birads_pred = self.classifier(fused)  # (B, num_classes)

        # Uncertainty estimation
        mean_u = self.uncertainty_mean(fused)
        log_var = self.uncertainty_log_var(fused)
        uncertainty = torch.exp(log_var)

        return birads_pred, uncertainty
    


class HierarchicalFusionViT(nn.Module):
    def __init__(self, num_classes=6, embed_dim=768, num_heads=8):
        super().__init__()
        self.dynamic_d = ViTBackbone(1)
        self.dynamic_f = ViTBackbone(1)
        self.anatomical = ViTBackbone(2)
        self.functional = ViTBackbone(2)

        # Stage 1: Intra-modality fusion
        self.attn_d = ModalityAttentionFusion(embed_dim, num_heads)
        self.attn_f = ModalityAttentionFusion(embed_dim, num_heads)

        # Stage 2: Cross-modality fusion (Static anatomical + functional)
        self.cross_static = ModalityAttentionFusion(embed_dim, num_heads)

        # Stage 3: Global fusion across all branches
        self.global_fusion = ConfidenceGate(embed_dim, 3)

        # Heads
        self.classifier = nn.Linear(embed_dim, num_classes)
        self.uncertainty_mean = nn.Linear(embed_dim, 1)
        self.uncertainty_log_var = nn.Linear(embed_dim, 1)

    def forward(self, d0, d1, d2, d3, d4, d5,
                      f1, f2, f3, f4, f5,
                      t1, t2, adc, dif):
        # Dynamic sequences
        P_D = self.attn_d([self.dynamic_d(d) for d in [d0, d1, d2, d3, d4, d5]])
        P_F = self.attn_f([self.dynamic_f(f) for f in [f1, f2, f3, f4, f5]])

        # Anatomical and functional fusion
        P_A = self.anatomical(torch.cat([t1, t2], dim=1))
        P_func = self.functional(torch.cat([adc, dif], dim=1))
        P_static = self.cross_static([P_A, P_func])

        # Global fusion
        fused = self.global_fusion([P_D, P_F, P_static])
        birads_pred = self.classifier(fused)
        uncertainty = torch.exp(self.uncertainty_log_var(fused))
        return birads_pred, uncertainty

class IntermediateFusionViT(nn.Module):
    def __init__(self, num_classes=6, embed_dim=768, mid_dim=384):
        super().__init__()
        self.backbones = nn.ModuleDict({
            'dce': ViTBackbone(1),
            'f': ViTBackbone(1),
            'anat': ViTBackbone(2),
            'func': ViTBackbone(2),
        })

        self.fuse_proj = nn.ModuleDict({
            k: nn.Sequential(
                nn.Linear(embed_dim, mid_dim),
                nn.ReLU(),
                nn.Linear(mid_dim, embed_dim)
            ) for k in ['dce', 'f', 'anat', 'func']
        })

        self.final_fusion = nn.Sequential(
            nn.Linear(4 * embed_dim, embed_dim),
            nn.ReLU(),
            nn.LayerNorm(embed_dim)
        )

        self.classifier = nn.Linear(embed_dim, num_classes)
        self.uncertainty_mean = nn.Linear(embed_dim, 1)
        self.uncertainty_log_var = nn.Linear(embed_dim, 1)

    def _extract_and_fuse(self, images, key):
        feats = [self.backbones[key](img) for img in images]
        pooled = torch.stack([f.mean(dim=1) for f in feats], dim=1).mean(dim=1)  # Mean of mean-tokens
        return self.fuse_proj[key](pooled)

    def forward(self, d0, d1, d2, d3, d4, d5,
                      f1, f2, f3, f4, f5,
                      t1, t2, adc, dif):
        P_D = self._extract_and_fuse([d0, d1, d2, d3, d4, d5], 'dce')
        P_F = self._extract_and_fuse([f1, f2, f3, f4, f5], 'f')
        P_A = self._extract_and_fuse([torch.cat([t1, t2], dim=1)], 'anat')
        P_func = self._extract_and_fuse([torch.cat([adc, dif], dim=1)], 'func')

        merged = torch.cat([P_D, P_F, P_A, P_func], dim=-1)
        fused = self.final_fusion(merged)

        birads_pred = self.classifier(fused)
        uncertainty = torch.exp(self.uncertainty_log_var(fused))
        return birads_pred, uncertainty


class ExpertRouterFusion(nn.Module):
    def __init__(self, embed_dim, num_experts):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(embed_dim, 128),
            nn.ReLU(),
            nn.Linear(128, num_experts),
            nn.Softmax(dim=-1)
        )

    def forward(self, expert_tokens):
        mean = torch.stack(expert_tokens, dim=1).mean(dim=1)
        weights = self.gate(mean).unsqueeze(-1)
        weighted = torch.stack(expert_tokens, dim=1) * weights
        return weighted.sum(dim=1)

class MultiExpertViTFusion(nn.Module):
    def __init__(self, num_classes=6, embed_dim=768):
        super().__init__()
        self.experts = nn.ModuleList([
            ViTBackbone(1),  # DCE
            ViTBackbone(1),  # F
            ViTBackbone(2),  # Anatomical
            ViTBackbone(2)   # Functional
        ])
        self.router = ExpertRouterFusion(embed_dim, 4)

        self.classifier = nn.Linear(embed_dim, num_classes)
        self.uncertainty_mean = nn.Linear(embed_dim, 1)
        self.uncertainty_log_var = nn.Linear(embed_dim, 1)

    def forward(self, d0, d1, d2, d3, d4, d5,
                      f1, f2, f3, f4, f5,
                      t1, t2, adc, dif):
        dce_token = torch.stack([self.experts[0](img).mean(dim=1) for img in [d0, d1, d2, d3, d4, d5]], dim=1).mean(dim=1)
        f_token = torch.stack([self.experts[1](img).mean(dim=1) for img in [f1, f2, f3, f4, f5]], dim=1).mean(dim=1)
        anat_token = self.experts[2](torch.cat([t1, t2], dim=1)).mean(dim=1)
        func_token = self.experts[3](torch.cat([adc, dif], dim=1)).mean(dim=1)

        fused = self.router([dce_token, f_token, anat_token, func_token])
        birads_pred = self.classifier(fused)
        uncertainty = torch.exp(self.uncertainty_log_var(fused))
        return birads_pred, uncertainty

