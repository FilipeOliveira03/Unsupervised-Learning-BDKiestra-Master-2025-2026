import torch


def load_model_dino(device):
    model = torch.hub.load('facebookresearch/dino:main', 'dino_vits16')
    model.to(device)

    return model