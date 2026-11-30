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

    if layer > len(sample_names[0]) or layer < 1:
        raise ValueError(f"Layer cannot exceed 4 or be less than 1")
    
    layer_labels = []

    for sample in sample_names:
        if list(sample)[layer-1] == 'C':
            layer_labels.append(0)
        elif list(sample)[layer-1] == 'M':
            layer_labels.append(1)
        else:
            layer_labels.append(2)

    return np.array(layer_labels)
