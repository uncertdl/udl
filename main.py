import os
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import matplotlib.pyplot as plt

from model import CNN, HierarchicalCNN
from dataset import load_MNIST
from acquisition import (uniform, max_entropy, bald, var_ratios, mean_std,
                         predictive_variance_analytic, predictive_variance_mfvi, predictive_variance_random,
                         compute_analytic_posterior, compute_mfvi_posterior)


def train(model, X_train, y_train, X_val, y_val, epochs, batch_size, lr, device):
    model.train()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    X_train = torch.FloatTensor(X_train).to(device)
    y_train = torch.LongTensor(y_train).to(device)
    X_val = torch.FloatTensor(X_val).to(device)
    y_val = torch.LongTensor(y_val).to(device)
    
    train_dataset = torch.utils.data.TensorDataset(X_train, y_train)
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    
    for epoch in range(epochs):
        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
    
    model.eval()
    with torch.no_grad():
        val_outputs = model(X_val)
        _, predicted = torch.max(val_outputs.data, 1)
        accuracy = (predicted == y_val).float().mean().item()
    
    print(f'val acc: {accuracy}')

    return accuracy


def train_hierarchical(model, X_train, y_train, X_val, y_val, sigma_sq=1.0, s_sq=1.0, device='cpu'):
    model.eval()
    
    X_train_tensor = torch.FloatTensor(X_train).to(device)
    y_train_tensor = torch.LongTensor(y_train).to(device)
    X_val_tensor = torch.FloatTensor(X_val).to(device)
    y_val_tensor = torch.LongTensor(y_val).to(device)
    
    with torch.no_grad():
        features_train = model.extract_features(X_train_tensor)
    
    num_classes = 10
    targets_onehot = F.one_hot(y_train_tensor, num_classes=num_classes).float()
    
    if model.inference_method == 'analytic':
        Mu, Sigma = compute_analytic_posterior(features_train, targets_onehot, sigma_sq, s_sq)
        model.posterior_mu = Mu
        model.posterior_sigma = Sigma
    elif model.inference_method == 'mfvi':
        Mu, variances = compute_mfvi_posterior(features_train, targets_onehot, sigma_sq, s_sq)
        model.posterior_mu = Mu
        model.posterior_sigma = variances
    else:
        raise ValueError(f"Unknown inference method: {model.inference_method}")
    
    with torch.no_grad():
        val_outputs = model(X_val_tensor)
        _, predicted = torch.max(val_outputs.data, 1)
        accuracy = (predicted == y_val_tensor).float().mean().item()

    print(f'val acc: {accuracy}')
    
    return accuracy


def eval(model, X, y, device, T=100, determ=False, use_ensemble=False):
    X_tensor = torch.FloatTensor(X).to(device)
    y_tensor = torch.LongTensor(y).to(device)
    
    if isinstance(model, HierarchicalCNN):
        model.eval()
        with torch.no_grad():
            output = model(X_tensor)
            num_classes = 10
            y_onehot = F.one_hot(y_tensor, num_classes=num_classes).float()
            mse = ((output - y_onehot) ** 2).mean().item()
            rmse = np.sqrt(mse)

            acc = (output.argmax(dim=1) == y_tensor).float().mean().item()
        return rmse, acc
    
    if use_ensemble:
        outputs = []
        with torch.no_grad():
            for m in model:
                m.eval()
                output = m(X_tensor)
                probs = F.softmax(output, dim=-1)
                outputs.append(probs)
        avg_outputs = torch.stack(outputs).mean(dim=0)
        _, predicted = torch.max(avg_outputs.data, 1)
        accuracy = (predicted == y_tensor).float().mean().item()
        return accuracy
    
    if determ:
        model.eval()
    else:
        model.train()
    
    outputs = []
    with torch.no_grad():
        for _ in range(1 if determ else T):
            output = model(X_tensor)
            probs = F.softmax(output, dim=-1)
            outputs.append(probs)
    
    avg_outputs = torch.stack(outputs).mean(dim=0)
    _, predicted = torch.max(avg_outputs.data, 1)
    accuracy = (predicted == y_tensor).float().mean().item()
    
    return accuracy


def active_learn(
    query_strategy,
    X_val, y_val,
    X_test, y_test,
    X_pool, y_pool,
    X_init, y_init,
    model_class,
    epochs, batch_size, lr,
    T=100,
    n_query_iter=100,
    n_query=10,
    determ=False,
    device='cpu',
    is_hierarchical=False,
    inference_method=None,
    sigma_sq=1.0,
    s_sq=1.0,
    use_ensemble=False
):
    X_training = X_init.copy()
    y_training = y_init.copy()
    
    if use_ensemble:
        models = [model_class().to(device) for _ in range(T)]
    elif is_hierarchical:
        model = model_class().to(device)
        model.inference_method = inference_method
        model.sigma_sq = sigma_sq
        model.s_sq = s_sq
    else:
        model = model_class().to(device)
    
    if use_ensemble:
        for model in models:
            train(model, X_training, y_training, X_val, y_val, epochs, batch_size, lr, device)
        model = models
    elif is_hierarchical:
        train_hierarchical(model, X_training, y_training, X_val, y_val, sigma_sq, s_sq, device)
    else:
        train(model, X_training, y_training, X_val, y_val, epochs, batch_size, lr, device)
    
    perf_hist = [eval(model, X_test, y_test, device, T=T, determ=determ, use_ensemble=use_ensemble)]
    
    for index in range(n_query_iter):
        if is_hierarchical:
            query_idx, query_instance = query_strategy(
                model, X_pool, n_query=n_query, T=T, determ=determ, device=device,
                sigma_sq=sigma_sq, s_sq=s_sq
            )
        else:
            query_idx, query_instance = query_strategy(
                model, X_pool, n_query=n_query, T=T, determ=determ, device=device,
                use_ensemble=use_ensemble
            )
        
        X_training = np.concatenate([X_training, X_pool[query_idx]], axis=0)
        y_training = np.concatenate([y_training, y_pool[query_idx]], axis=0)
        
        X_pool = np.delete(X_pool, query_idx, axis=0)
        y_pool = np.delete(y_pool, query_idx, axis=0)
        
        if use_ensemble:
            models = [model_class().to(device) for _ in range(T)]
        elif is_hierarchical:
            pass
        else:
            model = model_class().to(device)
        
        if use_ensemble:
            for model in models:
                train(model, X_training, y_training, X_val, y_val, epochs, batch_size, lr, device)
            model = models
        elif is_hierarchical:
            train_hierarchical(model, X_training, y_training, X_val, y_val, sigma_sq, s_sq, device)
        else:
            train(model, X_training, y_training, X_val, y_val, epochs, batch_size, lr, device)
        
        model_accuracy_test = eval(model, X_test, y_test, device, T=T, determ=determ, use_ensemble=use_ensemble)
        if (index + 1) % 5 == 0:
            print(f"test acc {index+1}: {model_accuracy_test}")
        perf_hist.append(model_accuracy_test)
    
    return perf_hist


def run_experiment(acquisition, determ, args, device, datasets, is_hierarchical=False, inference_method=None, use_ensemble=False):
    if isinstance(acquisition, str):
        acq_func = globals().get(acquisition)
    else:
        acq_func = acquisition
    
    results = dict()
    
    avg_hist = []
    
    if is_hierarchical:
        acq_func_name = str(acq_func.__name__) + "-" + inference_method + "-determ=" + str(determ)
        model_class = HierarchicalCNN
    else:
        acq_func_name = str(acq_func.__name__) + "-determ=" + str(determ)
        if use_ensemble:
            acq_func_name = acq_func_name + "-ensemble"
        model_class = CNN
    
    for e in range(args.experiments):
        start_time = time.time()
        
        result = active_learn(
            query_strategy=acq_func,
            X_val=datasets["X_val"],
            y_val=datasets["y_val"],
            X_test=datasets["X_test"],
            y_test=datasets["y_test"],
            X_pool=datasets["X_pool"].copy(),
            y_pool=datasets["y_pool"].copy(),
            X_init=datasets["X_init"],
            y_init=datasets["y_init"],
            model_class=model_class,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            T=args.dropout_iter,
            n_query_iter=args.query_iter,
            n_query=args.query,
            determ=determ,
            device=device,
            is_hierarchical=is_hierarchical,
            inference_method=inference_method,
            sigma_sq=getattr(args, 'sigma_sq', 1.0),
            s_sq=getattr(args, 's_sq', 1.0),
            use_ensemble=use_ensemble
        )
        
        training_hist = result
        avg_hist.append(training_hist)
        
        elp = time.time() - start_time
        print(f"time: {elp}s")
    
    avg_hist = np.average(np.array(avg_hist), axis=0)
    results[acq_func_name] = avg_hist
    
    if not os.path.exists(args.result_dir):
        os.makedirs(args.result_dir)
    file_name = os.path.join(args.result_dir, acq_func_name + ".npy")
    np.save(file_name, avg_hist)
    
    return results


def plot_results(data: dict, save_path: str):
    plt.figure(figsize=(10, 6))
    for key in data.keys():
        plt.plot(data[key] if len(data[key].shape) == 1 else data[key][:, 0], label=key)
    plt.xlabel('Query Iteration')
    plt.ylabel('Test Accuracy')
    plt.title('Active Learning Results')
    plt.legend()
    plt.grid(True)
    plt.savefig(save_path)
    plt.show()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=1225)
    parser.add_argument("--experiments", type=int, default=3)
    parser.add_argument("--dropout_iter", type=int, default=100)
    parser.add_argument("--query_iter", type=int, default=100)
    parser.add_argument("--query", type=int, default=10)
    parser.add_argument("--val_size", type=int, default=100)
    parser.add_argument("--result_dir", type=str, default="result_npy")
    parser.add_argument("--sigma_sq", type=float, default=1.0)
    parser.add_argument("--s_sq", type=float, default=1.0)
    args = parser.parse_args()
    
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    datasets = load_MNIST(val_size=args.val_size)
    
    acquisition_list = [
        ("uniform", False),
        ("max_entropy", False),
        ("max_entropy", True),
        ("bald", False),
        ("bald", True),
        ("var_ratios", False),
        ("var_ratios", True),
        ("mean_std", False),
    ]
    
    hierarchical_acquisitions = [
        ("predictive_variance_analytic", "analytic"),
        ("predictive_variance_mfvi", "mfvi"),
        # ("predictive_variance_random", "analytic"),
        ("predictive_variance_random", "mfvi")
    ]
    
    all_results = dict()

    
    ####### Standard baselines
    for acquisition, determ in acquisition_list:
        results = run_experiment(acquisition, determ, args, device, datasets)
        all_results.update(results)

    
    ###### Hierarchical baselines
    for acquisition, inference_method in hierarchical_acquisitions:
        determ = False
        args.result_dir = "result_npy_ext"
        results = run_experiment(acquisition, determ, args, device, datasets, 
                                is_hierarchical=True, inference_method=inference_method)
        all_results.update(results)
    

    ####### Ensemble experiments (alternative to MC-dropout)
    for acquisition, determ in acquisition_list:
        if determ:
            continue
        args.result_dir = "result_npy_ensemble"
        args.dropout_iter = args.dropout_iter//10
        results = run_experiment(acquisition, determ, args, device, datasets, use_ensemble=True)
        all_results.update(results)
    

    plot_path = "results.pdf"
    plot_results(data=all_results, save_path=plot_path)


if __name__ == "__main__":
    main()

