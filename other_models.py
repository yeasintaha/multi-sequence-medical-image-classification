import torch 
import torch.nn as nn 
import timm 
from torchvision.models.video import r3d_18


class ResNetMultiSequence(nn.Module):
    def __init__(self, num_classes=6):
        super().__init__()
        self.resnet = timm.create_model('resnet50', pretrained=True, num_classes=0)
        original_conv1_weight = self.resnet.conv1.weight
        new_conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        new_conv1.weight.data = original_conv1_weight.mean(dim=1, keepdim=True)
        self.resnet.conv1 = new_conv1
        self.classifier = nn.Linear(2048 * 15, num_classes)

    def forward(self, t1, t2, f1, f2, f3, f4, f5, diff, adc, d0, d1, d2, d3, d4, d5):
        images = [t1, t2, f1, f2, f3, f4, f5, diff, adc, d0, d1, d2, d3, d4, d5]
        features = [self.resnet(img) for img in images]
        features = torch.cat(features, dim=1)
        return self.classifier(features)


# 3D ResNet-18
class ResNet3D(nn.Module):
    def __init__(self, num_classes=6):
        super().__init__()
        self.resnet3d = r3d_18(pretrained=True)
        self.resnet3d.stem[0] = nn.Conv3d(15, 64, kernel_size=(3, 7, 7), stride=(1, 2, 2), padding=(1, 3, 3))
        self.resnet3d.fc = nn.Linear(512, num_classes)

    def forward(self, t1, t2, f1, f2, f3, f4, f5, diff, adc, d0, d1, d2, d3, d4, d5):
        # Stack 15 sequences into [batch, 15, 1, H, W]
        images = [t1, t2, f1, f2, f3, f4, f5, diff, adc, d0, d1, d2, d3, d4, d5]
        x = torch.stack(images, dim=1)  # [batch, 15, 1, H, W]
        return self.resnet3d(x)

# ViT Baseline
class ViTBaseline(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()
        self.vit = timm.create_model('vit_base_patch16_224', pretrained=True, num_classes=0)
        # Modify patch_embed for 1-channel input
        original_patch_embed_weight = self.vit.patch_embed.proj.weight
        new_patch_embed = nn.Conv2d(1, 768, kernel_size=16, stride=16, bias=False)
        new_patch_embed.weight.data = original_patch_embed_weight.mean(dim=1, keepdim=True)
        self.vit.patch_embed.proj = new_patch_embed
        self.classifier = nn.Linear(768 * 15, num_classes)

    def forward(self, t1, t2, f1, f2, f3, f4, f5, diff, adc, d0, d1, d2, d3, d4, d5):
        images = [t1, t2, f1, f2, f3, f4, f5, diff, adc, d0, d1, d2, d3, d4, d5]
        features = [self.vit(img) for img in images]
        features = torch.cat(features, dim=1)
        return self.classifier(features)



class EfficientNetMultiSequence(nn.Module):
    def __init__(self, num_classes=6):
        super().__init__()
        self.effnet = timm.create_model('efficientnet_b4', pretrained=True, num_classes=0)
        # Modify conv_stem for 1-channel input
        original_conv_stem_weight = self.effnet.conv_stem.weight
        new_conv_stem = nn.Conv2d(1, 48, kernel_size=3, stride=2, padding=1, bias=False)
        new_conv_stem.weight.data = original_conv_stem_weight.mean(dim=1, keepdim=True)
        self.effnet.conv_stem = new_conv_stem
        self.classifier = nn.Linear(1792 * 15, num_classes)  # 1792 is EfficientNet-B4 feature dim

    def forward(self, t1, t2, f1, f2, f3, f4, f5, diff, adc, d0, d1, d2, d3, d4, d5):
        images = [t1, t2, f1, f2, f3, f4, f5, diff, adc, d0, d1, d2, d3, d4, d5]
        features = [self.effnet(img) for img in images]
        features = torch.cat(features, dim=1)
        return self.classifier(features)

class ConvNeXtMultiSequence(nn.Module):
    def __init__(self, num_classes=6):
        super().__init__()
        self.convnext = timm.create_model('convnext_base', pretrained=True, num_classes=0)
        # Modify stem for 1-channel input
        original_stem_weight = self.convnext.stem[0].weight
        new_stem = nn.Conv2d(1, 128, kernel_size=4, stride=4, bias=False)
        new_stem.weight.data = original_stem_weight.mean(dim=1, keepdim=True)
        self.convnext.stem[0] = new_stem
        self.classifier = nn.Linear(1024 * 15, num_classes)  # 1024 is ConvNeXt-Base feature dim

    def forward(self, t1, t2, f1, f2, f3, f4, f5, diff, adc, d0, d1, d2, d3, d4, d5):
        images = [t1, t2, f1, f2, f3, f4, f5, diff, adc, d0, d1, d2, d3, d4, d5]
        features = [self.convnext(img) for img in images]
        features = torch.cat(features, dim=1)
        return self.classifier(features)

class SwinTransformerMultiSequence(nn.Module):
    def __init__(self, num_classes=6):
        super().__init__()
        self.swin = timm.create_model('swin_base_patch4_window7_224', pretrained=True, num_classes=0)
        # Modify patch_embed for 1-channel input
        original_patch_embed_weight = self.swin.patch_embed.proj.weight
        new_patch_embed = nn.Conv2d(1, 128, kernel_size=4, stride=4, bias=False)
        new_patch_embed.weight.data = original_patch_embed_weight.mean(dim=1, keepdim=True)
        self.swin.patch_embed.proj = new_patch_embed
        self.classifier = nn.Linear(1024 * 15, num_classes)  # 1024 is Swin-Base feature dim

    def forward(self, t1, t2, f1, f2, f3, f4, f5, diff, adc, d0, d1, d2, d3, d4, d5):
        images = [t1, t2, f1, f2, f3, f4, f5, diff, adc, d0, d1, d2, d3, d4, d5]
        features = [self.swin(img) for img in images]
        features = torch.cat(features, dim=1)
        return self.classifier(features)