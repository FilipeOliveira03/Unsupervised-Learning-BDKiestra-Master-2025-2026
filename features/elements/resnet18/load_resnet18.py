import torch.nn as nn
import torchvision.models as models

def load_model_resnet18(device):

    resnet18 = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

    feature_extractor = nn.Sequential(*list(resnet18.children())[:-1])

    feature_extractor.to(device)

    return feature_extractor