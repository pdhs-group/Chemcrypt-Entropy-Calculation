from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any
import numpy as np
from scipy import stats
from attack_utils import *

from experiment import ExperimentConfiguration
from quantization import QuantizedExperiment

from sklearn.model_selection import LeaveOneGroupOut
from sklearn.model_selection import StratifiedKFold

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.decomposition import PCA

from sklearn.metrics import accuracy_score

@dataclass
class ModelExperiment:
    name: str
    data: np.ndarray
    labels: np.ndarray
    wavelengths: np.ndarray
    layer: int
    groups: np.ndarray
    quantized: bool
    dataset: str

    def __post_init__(self) -> None:
        if self.data.ndim != 2:
            raise ValueError("data must be a two-dimensional array")
        if self.labels.ndim != 1:
            raise ValueError("labels must be a one-dimensional array")
        if self.data.shape[0] != len(self.labels):
            raise ValueError("Each data row must have one label")
        if self.data.shape[1] != len(self.wavelengths):
            raise ValueError("Each data column must have one wavelength")
        if self.groups.ndim != 1 or len(self.groups) != len(self.data):
            raise ValueError("Each data row must have one group ID")

    @classmethod
    def from_experimentConfiguration(
        cls, 
        test_split: float = 0.34,
        show: bool = True,
        exp_layer: int = 0

        data = exp.data
        layer = exp_layer

            labels = create_layer_labels(exp.sample_names, exp_layer)
            labels = create_layer_labels(exp.sample_names,exp_layer)
            _, labels = np.unique(create_vector_label(exp.sample_names), axis=0, return_inverse=True)

        groups = cls._print_group_ids(
            exp.sample_names,
            exp.measurements_per_print,
            exp.group_total,
        )
            #train_data, valid_data, train_labels, valid_labels = train_test_split(train_data, train_labels, test_size=valid_split, shuffle=True, random_state=42)


        return cls(
            test=test_data,
            test_labels=test_labels,
            labels=labels,
            wavelengths=wavelengths,
            layer=exp_layer,
            groups=groups,
            quantized = False,
            dataset = "Stratifed-Group" if show else "Random-Test-Train"
        )

    @staticmethod
    def _print_group_ids(
        sample_names: np.ndarray,
        measurements_per_print: int,
        total_prints: int,
    ) -> np.ndarray:
        groups = np.full(len(sample_names), -1, dtype=int)
        for sample in np.unique(sample_names):
            sample_indices = np.flatnonzero(sample_names == sample)
            for print_index in range(total_prints):
                start = print_index * measurements_per_print
                end = start + measurements_per_print
                groups[sample_indices[start:end]] = print_index
        if np.any(groups < 0):
            raise ValueError("Some data rows were not assigned a print group")
        return groups

    @classmethod
    def from_Quantized_experimentConfiguration(
        cls, 
        Q_exp: QuantizedExperiment, 
        show: bool = True,
        exp_layer: int = 0
    ) -> ModelExperiment:
        data = Q_exp.values
        wavelengths = Q_exp.experiment.wavelengths

        if exp_layer > 0 and exp_layer <= 4:
            labels = create_layer_labels(Q_exp.experiment.sample_names, exp_layer)
        else:
            _, labels = np.unique(
                create_vector_label(Q_exp.experiment.sample_names),
                axis=0,
                return_inverse=True,
            )

        experiment = Q_exp.experiment
        groups = cls._print_group_ids(
            experiment.sample_names,
            experiment.measurements_per_print,
            experiment.group_total,
        )

        return cls(
            name=Q_exp.experiment.name + "-" + Q_exp.algorithm,
            data=data,
            labels=labels,
            wavelengths=wavelengths,
            layer=exp_layer,
            groups=groups,
            quantized = True,
            dataset = "Stratifed-Group" if show else "Random-Test-Train"
        )

class AttackModel(ABC):

    use_pca: bool = False
    n_components: int = 10
    random_state: int = 0
    variant: str | None = None

    @abstractmethod
    def build_estimator(self) -> tuple[str, Any]:
        raise NotImplementedError(f"{type(self).__name__} must implement build_estimator()")

    @property
    def model_name(self) -> str:
        return type(self).__name__

    def build_pipeline(self) -> Pipeline:
        #steps = [("scaler", StandardScaler())]
        steps = []
        if self.use_pca:
            steps.append(("pca", PCA(n_components=self.n_components)))
        steps.append(self.build_estimator())
        return Pipeline(steps)

    def describe(self, model: ModelExperiment) -> str:
        variant = f"-Type:{self.variant}" if self.variant else ""
        return (
            f"{model.name}-{model.layer}-{self.model_name}{variant}-dataset:{model.dataset}"
            f"-Quantized:{model.quantized}-PCA:{self.use_pca}-CV:True"
        )

    def attack(self, model: ModelExperiment) -> dict[str, Any]:
        desc = self.describe(model)
        perf_log = f"{model.name}/Algo_train_Perf.csv"
        result = self._cross_validate(model, desc, perf_log)
        return {"desc": desc, "model": self.model_name, "variant": self.variant, **result}

    def _fit(self, pipeline: Pipeline, X, y, desc: str, perf_log: str) -> None:
        with PerformanceMonitor(model_name=desc, log_file=perf_log):
            pipeline.fit(X, y)

    def _cross_validate(self, model: ModelExperiment, desc: str, perf_log: str) -> dict[str, Any]:
        data, labels, groups = model.data, model.labels, model.groups
        template = self.build_pipeline()

        fold_train, fold_test = [], []
        if model.dataset == "Random-Test-Train":
            _, class_counts = np.unique(labels, return_counts=True)
            n_splits = min(5, int(np.min(class_counts)))
            if n_splits < 2:
                raise ValueError(
                    "Stratified cross-validation requires at least 2 samples per class"
                )
            splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
            splits = splitter.split(data, labels)
        else:
            if np.unique(groups).size < 2:
                raise ValueError("LeaveOneGroupOut requires at least 2 unique groups")
            splits = LeaveOneGroupOut().split(data, labels, groups)

        for train_idx, test_idx in splits:
            pipeline = clone(template)  
            self._fit(pipeline, data[train_idx], labels[train_idx], desc, perf_log)
            fold_train.append(float(accuracy_score(labels[train_idx], pipeline.predict(data[train_idx]))))
            fold_test.append(float(accuracy_score(labels[test_idx], pipeline.predict(data[test_idx]))))

        max_acc = float(np.max(fold_test)) if fold_test else 0.0
        mean_train = float(np.mean(fold_train)) if fold_train else 0.0
        mean_test = float(np.mean(fold_test)) if fold_test else 0.0

        print(f"Model : {desc}")
        #print(f"{self.model_name} Attack Results:")
        print(f"Mean Train Cross Validation Accuracy: {mean_train:.4f}")
        print(f"Mean Test Cross Validation Accuracy:  {mean_test:.4f}")

        return {
            "mode": "cv",
            "fold_accuracies": fold_test,
            "max_accuracy": max_acc,
            "mean_train_accuracy": mean_train,
            "mean_accuracy": mean_test,
        }
  