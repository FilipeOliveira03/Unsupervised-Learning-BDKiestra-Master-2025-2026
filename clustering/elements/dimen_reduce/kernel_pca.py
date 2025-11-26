from sklearn.decomposition import KernelPCA

def reduce_kernel_pca(features, n_components, kernel='rbf'):
    kpca = KernelPCA(n_components=n_components, kernel=kernel)
    return kpca.fit_transform(features)