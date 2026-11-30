import pandas as pd
import sys
import shutil
import os
import json
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


def load_data(data_path, sample_name_path, wavelength_path):
    extinction = np.load(data_path)
    sample_names = np.load(sample_name_path)
    wavelengths = np.load(wavelength_path).round(2)
    return extinction, sample_names, wavelengths

def init(op_folder: str, subfolder: str):
    
    output_path = f"{op_folder}/{subfolder}"

    if os.path.isdir(output_path):
        shutil.rmtree(output_path)
        print(f"Clearing previous cache....")

    os.mkdir(output_path)
    print(f"\nOutput folder created in {op_folder} ")
    return output_path

def save_to_csv(data_array, subfolder, filename, idx = None, col = None):

    data_df = pd.DataFrame(data_array, index= idx, columns= col)
    data_df.to_csv(f"{subfolder}/{filename}.csv", index= idx is not None, header=col is not None)
    print(f"{filename}.csv - File created")

def _json_default(obj):
    """Fallback serializer for numpy types that json can't handle natively."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")

def save_dict_to_json(data_dict, output_filename):
    os.makedirs(os.path.dirname(output_filename) or ".", exist_ok=True)
    with open(output_filename, 'w') as json_file:
        json.dump(data_dict, json_file, indent=4, default=_json_default)
        print(f"{output_filename} - File created")

def save_output_to_txt(data, output_filename):
    with open(output_filename, 'w') as f:
        for item in data:
            f.write(f"{item}\n")
        print(f"{output_filename} - File Created")


def save_numpy_arrays_to_csv(data_array, sample_names, wavelengths, output_filename):
    pd.DataFrame(data_array, index=sample_names, columns=wavelengths).to_csv(
        output_filename,
        index=True,
    )


def data_to_dataframe(data, sample_names, wavelengths):
    return pd.DataFrame(data, index=sample_names, columns=wavelengths)


def pearson_coefficient(first, second):
    """Calculate the Pearson correlation coefficient between two vectors."""
    
    first = np.asarray(first, dtype=float)
    second = np.asarray(second, dtype=float)
    if first.shape != second.shape:
        raise ValueError("Pearson inputs must have the same shape")
    if first.ndim != 1:
        raise ValueError("Pearson inputs must be one-dimensional")

    first_centered = first - first.mean()
    second_centered = second - second.mean()
    denominator = np.linalg.norm(first_centered) * np.linalg.norm(second_centered)
    if denominator == 0:
        return float("nan")
    return float(np.dot(first_centered, second_centered) / denominator)


def combine_arrays(data, row, column):
    return np.block([
        [np.array([[""]]), column.astype(float).reshape(1, -1)],
        [row.astype(str).reshape(-1, 1), data.astype(float)],
    ])

def plot_series(X_axis,*series,labels=None,colors=None,title="Values vs Wavelength",xlabel = "Data",ylabel="Value",save_path=None):

    if not series:
        raise ValueError("At least one series is required")
    if labels is not None and len(labels) != len(series):
        raise ValueError("labels must match the number of series")
    if colors is not None and len(colors) != len(series):
        raise ValueError("colors must match the number of series")

    plt.figure()

    for index, series_data in enumerate(series):
        if len(series_data) == 2:
            values, series_label = series_data
            color = None if colors is None else colors[index]
        elif len(series_data) == 3:
            values, series_label, color = series_data
        else:
            raise ValueError("Each series must contain values and a label")

        if labels is not None:
            series_label = labels[index]
        plt.plot(X_axis, values, label=series_label, color=color)

    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.xticks(rotation=45)
    plt.legend()
    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close()
        return True
    else:
        plt.show()
        return False


def plot_wavelength_component(task):
	index, sample_names, values, wavelength, save_subdir = task
	plot_series(
		sample_names,
		(values, f"{wavelength} mm component", "b"),
		title=f"{wavelength} mm component distribution",
        xlabel="Sample_Names",
		ylabel="Values",
		save_path=f"{save_subdir}/{wavelength} distribution.png",
	)
	return index, wavelength

def plot_heatmap_matrix(data, save_path=None):
    matrix = np.asarray(data)
    if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[1] == 0:
        raise ValueError("data must be a non-empty 2D list")

    mask = np.triu(np.ones_like(data, dtype=bool))

    plt.figure(figsize = (18,18))
    plt.rcParams.update({'font.size': 12})
    sns.heatmap(matrix, cmap="coolwarm",vmin = -1, vmax = 1, center = 0, mask=mask)
    plt.xlabel("Wavelength indices")
    plt.ylabel("Wavelength indices")
    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close()
        return True

    plt.show()
    return False