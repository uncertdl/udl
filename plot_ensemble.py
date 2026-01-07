import matplotlib.pyplot as plt
import numpy as np
import os

def plot_results(data: dict, save_path: str):
    plt.figure(figsize=(4, 3))
    
    # plt.rcParams['font.size'] = 10
    
    # Sort keys by average value
    sorted_keys = sorted(data.keys(), key=lambda k: -np.mean(data[k][:100]))
    
    for key in sorted_keys:
        if 'False' in key:
            label = key.split('-')[0]
            # label = key.split('-')[0].split('_')[-1]
            linestyle = '-'
        else:
            label = key.split('-')[0] + ' (Deterministic)'
            linestyle = '-'
        # linestyle = '--' if 'True' in key else '-'
        plot_data = data[key][:100]
        # plot_data2 = data[key][:100, 1]
        x_axis = np.arange(0, len(plot_data)) * 10
        line1, = plt.plot(x_axis, plot_data, label=label, linestyle=linestyle)
        # plt.plot(x_axis, plot_data2, label=label + ' (MC-Dropout)', linestyle='--', color=line1.get_color())
    
    # plt.xlabel('Query Iteration')
    # plt.ylabel('Validation Accuracy')
    # plt.title('Active Learning Results')
    plt.legend(loc='lower right')
    
    plt.ylim(0.8, 1.0)
    # plt.ylim(0.22, 0.3)
    plt.xlim(0, 1000)
    
    plt.grid(True, linestyle='--', alpha=0.7)
    
    ax = plt.gca()
    ax.set_yticks(np.arange(0.8, 1.01, 0.02))
    # ax.set_yticks(np.arange(0.22, 0.31, 0.02))
    ax.set_xticks(np.arange(0, 1001, 100))
    
    plt.savefig(save_path)

if __name__ == "__main__":
    result_dir = 'result_npy'
    # result_dir = 'result_npy_ext'
    result_dir = 'result_npy_ensemble'
    result_files = os.listdir(result_dir)
    results = dict()
    for file in result_files:
        # if not file.endswith('False.npy'):
        if not file.endswith('.npy'):
        # if not file.startswith('max'):
            continue
        data = np.load(os.path.join(result_dir, file))
        # data2 = np.load(os.path.join(result_dir, file).replace('_ensemble', '').replace('-ensemble', ''))
        # Print the index of first value larger than 0.9 in the first 100 steps, compare only the first column
        vals = data[:100]
        greater = np.where(vals > 0.9)[0]
        if len(greater) > 0:
            print(f"{file}: First index > 0.9 is {greater[0]}")
        
        results[file.replace('.npy', '')] = data
        # results[file.replace('.npy', '')] = np.stack([data, data2], axis=1)
    plot_results(results, f'{result_dir}/results.pdf')
        