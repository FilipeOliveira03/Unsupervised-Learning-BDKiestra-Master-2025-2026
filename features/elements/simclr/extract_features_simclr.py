import torch


def extract_features_simclr(datasets, device, simclr_model):

    image_names = []
    features_extracted = []

    simclr_model.eval()

    with torch.no_grad():
        for dataloader, batch_image_names in datasets:
            img_idx = 0

            for imgs_batch in dataloader:
                imgs = imgs_batch[0].to(device)

                if imgs.dim() == 3:
                    imgs = imgs.unsqueeze(0)

                # Forward pass (em batch, não uma por uma)
                outputs = simclr_model.encoder(imgs)

                # Armazena as features e nomes correspondentes
                batch_size = imgs.size(0)
                names = batch_image_names[img_idx:img_idx + batch_size]
                img_idx += batch_size

                image_names.extend(names)
                features_extracted.append(outputs.cpu())

    all_features = torch.cat(features_extracted, dim=0)

    print(f"Total images: {len(image_names)}")
    print(f"Total feat extracted: {len(all_features)}")

    return image_names, all_features