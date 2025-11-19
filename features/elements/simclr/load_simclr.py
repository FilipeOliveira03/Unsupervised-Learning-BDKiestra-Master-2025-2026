from simclr import SimCLR
import torchvision.models as models

def load_model_simclr(device, use_resnet50: bool):

    resnet18 = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    resnet50 = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)

    projection_dim = 64

    n_features_res18 = resnet18.fc.in_features
    model = SimCLR(resnet18, projection_dim, n_features_res18)

    if use_resnet50:
        n_features_res50 = resnet50.fc.in_features
        model = SimCLR(resnet50, projection_dim, n_features_res50)

    model.to(device)

    return model