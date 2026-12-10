import numpy as np
import csv
import time
import threading
import psutil
from datetime import datetime
from pathlib import Path

class PerformanceMonitor:
    def __init__(self, model_name, log_file=None, interval=1):
        self.model_name = model_name
        self.log_file = Path(log_file)  # Converts string path to a cross-platform Path object
        self.interval = interval
        self.running = False
        self.peak_ram_mb = 0
        self.cpu_readings = []
        self.process = psutil.Process()

    def _get_total_rss_mb(self):
        mem = self.process.memory_info().rss
        for child in self.process.children(recursive=True):
            try:
                mem += child.memory_info().rss
            except psutil.NoSuchProcess:
                pass
        return mem / (1024 ** 2)

    def _monitor(self):
        psutil.cpu_percent(interval=None)
        while self.running:
            self.peak_ram_mb = max(self.peak_ram_mb, self._get_total_rss_mb())
            self.cpu_readings.append(psutil.cpu_percent(interval=None))
            time.sleep(self.interval)

    def _save_to_csv(self):
        # Create parent folders automatically if they don't exist yet
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        
        file_exists = self.log_file.is_file()
        with self.log_file.open(mode="a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(["timestamp", "model", "time_sec", "peak_ram_mb", "avg_cpu_pct"])
            writer.writerow([
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                self.model_name,
                round(self.elapsed_time, 4),
                round(self.peak_ram_mb, 2),
                round(self.avg_cpu, 1)
            ])

    def __enter__(self):
        self.peak_ram_mb = self._get_total_rss_mb()
        self.running = True
        self.thread = threading.Thread(target=self._monitor, daemon=True)
        self.thread.start()
        self.start_time = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.elapsed_time = time.perf_counter() - self.start_time
        self.running = False
        self.thread.join()
        self.avg_cpu = sum(self.cpu_readings) / len(self.cpu_readings) if self.cpu_readings else 0
        
        if exc_type is None:
            self._save_to_csv()


def create_layer_labels(sample_names, layer: int):
    n_layers = len(sample_names[0])
    if layer < 1 or layer > n_layers:
        raise ValueError(f"Layer must be between 1 and {n_layers}")

    mapping = {'C': 0, 'M': 1, 'Y': 2}
    return np.array([mapping[s[layer - 1]] for s in sample_names])

def create_vector_label(sample_names):
    # (N, layers) array: one C=0, M=1, Y=2 value per layer (for vector-output models)
    layer_labels = []

    mapping = {'C': 0, 'M': 1, 'Y': 2}
    layer_labels = [[mapping[ch] for ch in sample] for sample in sample_names]

    return np.array(layer_labels)

def create_class_label(sample_names):
    # (N,) array: every full configuration (e.g. "CCMY") is its own class (base-3 id)
    class_labels = []
    digit = {'C': 0, 'M': 1}

    for sample in sample_names:
        value = 0
        for ch in sample:
            value = value * 3 + digit.get(ch, 2)
        class_labels.append(value)

    return np.array(class_labels)

def label_accuracy(y_true, y_pred) -> float:
    # Exact-match accuracy; for (N, k) vector labels a row is correct only if all k values match
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if y_true.ndim == 1:
        return float(np.mean(y_true == y_pred))
    return float(np.mean(np.all(y_true == y_pred.reshape(y_true.shape), axis=1)))

def assign_group_buckets(total_groups: int,test_split: float) -> dict[int, str]:

    if total_groups < 3:
        raise ValueError("At least 3 groups are required for a train/valid/test split")

    #n_valid = max(1, int(np.floor(valid_split * total_groups + 0.1)))
    n_test = max(1, int(np.floor(test_split * total_groups + 0.1)))
    #n_train = total_groups - n_valid - n_test
    n_train = total_groups - n_test
    if n_train < 1:
        raise ValueError("Splits leave no groups for training")

    buckets: dict[int, str] = {}
    for g in range(total_groups):
        if g < n_train:
            buckets[g] = "train"
        #elif g < n_train + n_valid:
        #    buckets[g] = "valid"
        else:
            buckets[g] = "test"
    return buckets
