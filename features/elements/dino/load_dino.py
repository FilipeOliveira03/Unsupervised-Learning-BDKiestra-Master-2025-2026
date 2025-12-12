import torch
from torch import nn


def load_model_dino(model_name, device, is_resnet = False):
    repodir_dino = 'facebookresearch/dino:main'
    #repodir_dinov2 = 'facebookresearch/dinov2'

    model = torch.hub.load(repodir_dino, model_name)
    if is_resnet:
        model.fc = nn.Identity()
    model.to(device)

    return model