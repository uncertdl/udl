import torch
import torch.nn.functional as F
import numpy as np

def compute_analytic_posterior(features, targets, sigma_sq=1.0, s_sq=1.0):
    N, D = features.shape
    I = torch.eye(D).to(features.device)
    
    PhiT_Phi = features.t() @ features 
    
    Precision = (1.0/sigma_sq) * PhiT_Phi + (1.0/s_sq) * I
    
    Sigma = torch.linalg.inv(Precision)
    
    PhiT_Y = features.t() @ targets
    Mu = (1.0/sigma_sq) * Sigma @ PhiT_Y
    
    return Mu, Sigma


def compute_mfvi_posterior(features, targets, sigma_sq=1.0, s_sq=1.0):
    Mu, _ = compute_analytic_posterior(features, targets, sigma_sq, s_sq)
    
    Phi_sq_sum = (features ** 2).sum(dim=0)
    precision_diag = (1.0/sigma_sq) * Phi_sq_sum + (1.0/s_sq)
    variances = 1.0 / precision_diag
    
    return Mu, variances


def predict_analytic(features_new, Mu, Sigma, sigma_sq=1.0):
    pred_mean = features_new @ Mu
    
    term2 = ((features_new @ Sigma) * features_new).sum(dim=1)
    pred_var = sigma_sq + term2
    
    return pred_mean, pred_var


def predict_mfvi(features_new, Mu, variances, sigma_sq=1.0):
    pred_mean = features_new @ Mu
    
    term2 = (features_new ** 2 @ variances)
    pred_var = sigma_sq + term2
    
    return pred_mean, pred_var


def infer(model, X_pool, T=100, determ=False, device='cpu'):
    random_subset = np.random.choice(range(len(X_pool)), size=min(2000, len(X_pool)), replace=False)
    X_subset = torch.FloatTensor(X_pool[random_subset]).to(device)
    
    if determ:
        model.eval()
    else:
        model.train()
    
    outputs = []
    with torch.no_grad():
        for _ in range(1 if determ else T):
            output = model(X_subset)
            probs = F.softmax(output, dim=-1)
            outputs.append(probs.cpu().numpy())
    
    outputs = np.stack(outputs)
    
    return outputs, random_subset


def infer_ensemble(models, X_pool, T=100, determ=False, device='cpu'):
    random_subset = np.random.choice(range(len(X_pool)), size=min(2000, len(X_pool)), replace=False)
    X_subset = torch.FloatTensor(X_pool[random_subset]).to(device)
    
    outputs = []
    with torch.no_grad():
        for model in models:
            model.eval()
            output = model(X_subset)
            probs = F.softmax(output, dim=-1)
            outputs.append(probs.cpu().numpy())
    
    outputs = np.stack(outputs)
    
    return outputs, random_subset


def uniform(model, X_pool, n_query=10, T=100, determ=False, device='cpu', use_ensemble=False):
    query_idx = np.random.choice(range(len(X_pool)), size=n_query, replace=False)
    return query_idx, X_pool[query_idx]


def shannon_entropy(model, X_pool, T=100, E_H=False, determ=False, device='cpu', use_ensemble=False):
    if use_ensemble:
        outputs, random_subset = infer_ensemble(model, X_pool, T, determ, device)
    else:
        outputs, random_subset = infer(model, X_pool, T, determ, device)
    pc = outputs.mean(axis=0)
    H = (-pc * np.log(pc + 1e-10)).sum(axis=-1)
    
    if E_H:
        E = -np.mean(np.sum(outputs * np.log(outputs + 1e-10), axis=-1), axis=0)
        return H, E, random_subset
    return H, random_subset


def max_entropy(model, X_pool, n_query=10, T=100, determ=False, device='cpu', use_ensemble=False):
    acquisition, random_subset = shannon_entropy(model, X_pool, T, determ=determ, device=device, use_ensemble=use_ensemble)
    idx = (-acquisition).argsort()[:n_query]
    query_idx = random_subset[idx]
    return query_idx, X_pool[query_idx]


def bald(model, X_pool, n_query=10, T=100, determ=False, device='cpu', use_ensemble=False):
    H, E_H, random_subset = shannon_entropy(model, X_pool, T, E_H=True, determ=determ, device=device, use_ensemble=use_ensemble)
    acquisition = H - E_H
    idx = (-acquisition).argsort()[:n_query]
    query_idx = random_subset[idx]
    return query_idx, X_pool[query_idx]


def var_ratios(model, X_pool, n_query=10, T=100, determ=False, device='cpu', use_ensemble=False):
    if use_ensemble:
        outputs, random_subset = infer_ensemble(model, X_pool, T, determ, device)
    else:
        outputs, random_subset = infer(model, X_pool, T, determ, device)
    preds = np.argmax(outputs, axis=2)
    
    mode_preds = []
    counts = []
    for i in range(preds.shape[1]):
        unique, counts_i = np.unique(preds[:, i], return_counts=True)
        mode_idx = np.argmax(counts_i)
        mode_preds.append(unique[mode_idx])
        counts.append(counts_i[mode_idx])
    
    counts = np.array(counts)
    acquisition = (1 - counts / preds.shape[0]).reshape((-1,))
    idx = (-acquisition).argsort()[:n_query]
    query_idx = random_subset[idx]
    return query_idx, X_pool[query_idx]


def mean_std(model, X_pool, n_query=10, T=100, determ=False, device='cpu', use_ensemble=False):
    if use_ensemble:
        outputs, random_subset = infer_ensemble(model, X_pool, T, determ, device)
    else:
        outputs, random_subset = infer(model, X_pool, T, determ, device)
    sigma_c = np.std(outputs, axis=0)
    acquisition = np.mean(sigma_c, axis=-1)
    idx = (-acquisition).argsort()[:n_query]
    query_idx = random_subset[idx]
    return query_idx, X_pool[query_idx]


def predictive_variance_analytic(model, X_pool, n_query=10, T=100, determ=False, device='cpu', 
                                  sigma_sq=1.0, s_sq=1.0):
    random_subset = np.random.choice(range(len(X_pool)), size=min(2000, len(X_pool)), replace=False)
    X_subset = torch.FloatTensor(X_pool[random_subset]).to(device)
    
    model.eval()
    with torch.no_grad():
        features_pool = model.extract_features(X_subset)
    
    if model.posterior_mu is not None and model.posterior_sigma is not None:
        Mu, Sigma = model.posterior_mu, model.posterior_sigma
        
        _, pred_var = predict_analytic(features_pool, Mu, Sigma, sigma_sq)
        
        acquisition = pred_var.cpu().numpy()
    else:
        acquisition = np.random.rand(len(random_subset))
    
    idx = (-acquisition).argsort()[:n_query]
    query_idx = random_subset[idx]
    return query_idx, X_pool[query_idx]


def predictive_variance_mfvi(model, X_pool, n_query=10, T=100, determ=False, device='cpu',
                             X_training=None, y_training=None, sigma_sq=1.0, s_sq=1.0):
    random_subset = np.random.choice(range(len(X_pool)), size=min(2000, len(X_pool)), replace=False)
    X_subset = torch.FloatTensor(X_pool[random_subset]).to(device)
    
    model.eval()
    with torch.no_grad():
        features_pool = model.extract_features(X_subset)
    
    if model.posterior_mu is not None and model.posterior_sigma is not None:
        Mu, variances = model.posterior_mu, model.posterior_sigma
        
        _, pred_var = predict_mfvi(features_pool, Mu, variances, sigma_sq)
        
        acquisition = pred_var.cpu().numpy()
    else:
        acquisition = np.random.rand(len(random_subset))
    
    idx = (-acquisition).argsort()[:n_query]
    query_idx = random_subset[idx]
    return query_idx, X_pool[query_idx]


def predictive_variance_random(model, X_pool, n_query=10, T=100, determ=False, device='cpu',
                             X_training=None, y_training=None, sigma_sq=1.0, s_sq=1.0):
    query_idx = np.random.choice(range(len(X_pool)), size=n_query, replace=False)
    return query_idx, X_pool[query_idx]