def reduce_dim_features(features):
    if features.ndim > 2:
        print(f"[INFO] Flattening features from shape {features.shape}")
        return features.reshape(features.shape[0], -1)
    else:
        return features