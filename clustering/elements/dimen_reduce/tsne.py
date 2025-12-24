from sklearn.decomposition import FactorAnalysis

def fact_anal_reduce_features(features, n_components, random_state):
    fact_anal = FactorAnalysis(n_components=n_components, random_state=random_state)
    reduced_feats = fact_anal.fit_transform(features)

    return reduced_feats