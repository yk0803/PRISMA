"""Shared helpers for the PRISMA re-run (EAAI revision, Oct 2026)."""
import os
import random

import numpy as np
import torch
import torch.nn as nn
from torchvision import datasets, models, transforms

IMG_EXT = ('.jpg', '.jpeg', '.png')

# Same preprocessing as the original FR_Train.ipynb / Target Vectors.ipynb (Resize(224) + ToTensor,
# no ImageNet normalisation). CenterCrop is a no-op for the square MTF images and only guards
# against non-square files breaking batching.
def eval_tf(size=224):
    return transforms.Compose([transforms.Resize(size), transforms.CenterCrop(size), transforms.ToTensor()])


EVAL_TF = eval_tf(224)


def seed_all(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def image_folder(root, size=224):
    """ImageFolder with sorted class order."""
    return datasets.ImageFolder(root, transform=eval_tf(size))


def build_model(arch, num_classes, pretrained=True, weights_name=None):
    w = 'IMAGENET1K_V1' if pretrained and not os.environ.get('PRISMA_TEST') else None
    if arch == 'vit_b_16' and weights_name == 'swag' and w:
        w = 'IMAGENET1K_SWAG_LINEAR_V1'  # 224px SWAG features: far stronger for small-data fine-tuning
    if arch == 'convnext_base':
        m = models.convnext_base(weights=w)
        m.classifier[2] = nn.Linear(m.classifier[2].in_features, num_classes)
    elif arch == 'resnet101':
        m = models.resnet101(weights=w)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
    elif arch == 'vgg16':
        m = models.vgg16(weights=w)
        m.classifier[6] = nn.Linear(m.classifier[6].in_features, num_classes)
    elif arch == 'efficientnet_b0':
        m = models.efficientnet_b0(weights=w)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
    elif arch == 'mobilenet_v3_large':
        m = models.mobilenet_v3_large(weights=w)
        m.classifier[3] = nn.Linear(m.classifier[3].in_features, num_classes)
    elif arch == 'vit_b_16':
        m = models.vit_b_16(weights=w)
        m.heads.head = nn.Linear(m.heads.head.in_features, num_classes)
    elif arch == 'dinov2_vitb14':
        import timm
        return timm.create_model('vit_base_patch14_dinov2', pretrained=pretrained, num_classes=num_classes, img_size=224)
    elif arch == 'facenet_ir':
        # embedding-architecture victim: VGGFace2-pretrained InceptionResnetV1 backbone + classification head.
        # Trained on protected images (poisoning scenario); expects 160x160 input (use --img-size 160).
        from facenet_pytorch import InceptionResnetV1
        pre = 'vggface2' if (pretrained and not os.environ.get('PRISMA_TEST')) else None
        enc = InceptionResnetV1(pretrained=pre)

        class FaceNetClf(nn.Module):
            def __init__(self):
                super().__init__()
                self.enc = enc
                self.head = nn.Linear(512, num_classes)

            def forward(self, x):
                return self.head(self.enc(x))
        m = FaceNetClf()
    else:
        raise ValueError(arch)
    return m


ARCHES = ['convnext_base', 'resnet101', 'vgg16', 'efficientnet_b0', 'mobilenet_v3_large', 'vit_b_16']


def gap_features(convnext, x):
    """Pooled ConvNeXt backbone features, exactly as in Target Vectors.ipynb (no LayerNorm)."""
    return nn.functional.adaptive_avg_pool2d(convnext.features(x), 1).flatten(1)


def list_images(root):
    """[(path, class_name)] for root/<class>/<image>, sorted."""
    out = []
    for cls in sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))):
        for f in sorted(os.listdir(os.path.join(root, cls))):
            if f.lower().endswith(IMG_EXT):
                out.append((os.path.join(root, cls, f), cls))
    return out
