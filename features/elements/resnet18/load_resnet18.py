import torch.nn as nn
import torchvision.models as models

def load_model_resnet(device, use_resnet50: bool):

    resnet = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

    if use_resnet50:
        resnet= models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)

    feature_extractor = nn.Sequential(*list(resnet.children())[:-1])

    feature_extractor.to(device)

    return feature_extractor