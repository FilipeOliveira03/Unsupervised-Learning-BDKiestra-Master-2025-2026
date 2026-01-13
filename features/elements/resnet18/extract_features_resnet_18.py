import torch

def extract_features_resnet(datasets, device, resnet18_model):
    image_names = []
    features_extracted = []

    resnet18_model.eval()

    with torch.no_grad():
        for dataloader, batch_image_names in datasets:
            name_idx = 0

            for imgs_batch in dataloader:
                imgs = imgs_batch[0].to(device)

                for single_img in imgs:
                    imgs = single_img.to(device)

                    if imgs.dim() == 3:
                        imgs = imgs.unsqueeze(0)

                    img_name = batch_image_names[name_idx]
                    image_names.append(img_name)
                    name_idx += 1

                    outputs = resnet18_model(imgs)
                    features_extracted.append(outputs.cpu())

    print(f"Total images: {len(image_names)}")
    print(f"Total feat extracted: {len(features_extracted)}")
    #print(f"Shape of features: {features_extracted.shape}")

    return image_names, features_extracted