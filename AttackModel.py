from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any
import numpy as np
from scipy import stats
from attack_utils import *

from experiment import ExperimentConfiguration
from quantization import QuantizedExperiment

from sklearn.model_selection import GroupShuffleSplit
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.model_selection import StratifiedGroupKFold

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.decomposition import PCA

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

@dataclass
class ModelExperiment:
    name: str
    data: np.ndarray
    train: np.ndarray
    train_labels: np.ndarray
    #valid: np.ndarray
    #valid_labels: np.ndarray
    test: np.ndarray
    test_labels: np.ndarray
    labels: np.ndarray
    wavelengths: np.ndarray
    layer: int
    groups: np.ndarray
    configuration_groups: np.ndarray
    quantized: bool
    dataset: str

    def __post_init__(self) -> None:
        if self.data.ndim != 2:
            raise ValueError("data must be a two-dimensional array")
        if self.labels.ndim not in (1, 2):
            raise ValueError("labels must be a one- or two-dimensional array")
        if self.data.shape[0] != len(self.labels):
            raise ValueError("Each data row must have one label")
        if self.data.shape[1] != len(self.wavelengths):
            raise ValueError("Each data column must have one wavelength")
        if self.groups.ndim != 1 or len(self.groups) != len(self.data):
            raise ValueError("Each data row must have one print-group ID")
        if self.configuration_groups.ndim != 1 or len(self.configuration_groups) != len(self.data):
            raise ValueError("Each data row must have one configuration-group ID")
        if self.train.ndim != 2:
            raise ValueError("Training data must be two-dimensional")
        #if self.valid.ndim != 2:
            raise ValueError("Validation data must be two-dimensional")
        if self.test.ndim != 2:
            raise ValueError("Test data must be two-dimensional")        

    @classmethod
    def from_experimentConfiguration(
        cls, 
        exp: ExperimentConfiguration, 
        train_split: float = 0.66, 
        #valid_split: float = 0.33, 
        test_split: float = 0.34,
        exp_layer: int = 0,
        unseen_configs_cv: bool = False,
    ) -> ModelExperiment:
  
        # Splits an ExperimentConfiguration into train, validation, and test sets. If group_by_print is True, splits 1:1:1 across the physical print sessions/groups.

        #if show:
            #if abs(train_split + valid_split + test_split - 1.0) > 1e-5:
        if abs(train_split + test_split - 1.0) > 1e-5:
                raise ValueError("Train and test splits must sum to 1.0")
        #elif abs(train_split + test_split - 1.0) > 1e-5 or not 0 < valid_split < 1:
        #    raise ValueError(
        #        "For random splitting, train_split + test_split must sum to 1.0, "
        #        "and valid_split must be between 0 and 1"
        #    )

        data = exp.data
        wavelengths = exp.wavelengths
        layer = exp_layer

        if exp_layer > 0 and exp_layer <= 4:
            labels = create_layer_labels(exp.sample_names,exp_layer)
        elif exp_layer == 0:
            labels = create_class_label(exp.sample_names)   # one class per configuration
        else:
            labels = create_vector_label(exp.sample_names)  # (N, 4) vector label

        groups = cls._print_group_ids(
            exp.sample_names, exp.measurements_per_print
        )
        _, configuration_groups = np.unique(exp.sample_names, return_inverse=True)

        if unseen_configs_cv:
            splitter = GroupShuffleSplit(n_splits=1, test_size=test_split, random_state=42)
            train_idx, test_idx = next(splitter.split(data, labels, configuration_groups))
            train_data, test_data = data[train_idx], data[test_idx]
            train_labels, test_labels = labels[train_idx], labels[test_idx]
        else:
            train_idx, valid_idx, test_idx = [], [], []

            rows_per_print = exp.measurements_per_print
            total_prints = exp.group_total
            
            #buckets = assign_group_buckets(total_prints, train_split, valid_split, test_split)
            buckets = assign_group_buckets(total_prints, test_split)

            for sample in exp.variation_names:
                mask = exp.sample_names == sample
                sample_row_indices = np.where(mask)[0]
                
                for print_idx in range(total_prints):
                    start = print_idx * rows_per_print
                    end = (print_idx + 1) * rows_per_print
                    print_indices = sample_row_indices[start:end]
                    # Assign each print session to train, valid, or test based on print index rotation
                    bucket = buckets[print_idx]
                    if bucket == "train":
                        train_idx.extend(print_indices)
                    #elif bucket == "valid":
                    #    valid_idx.extend(print_indices)
                    else:
                        test_idx.extend(print_indices)

            train_idx = np.array(train_idx)
            #valid_idx = np.array(valid_idx)
            test_idx = np.array(test_idx)

            train_data = data[train_idx]
            #valid_data = data[valid_idx]
            test_data = data[test_idx]

            train_labels = labels[train_idx]
            #valid_labels = labels[valid_idx]
            test_labels = labels[test_idx]

        return cls(
            name=exp.name,
            data=data,
            train=train_data,
            train_labels=train_labels,
            #valid=valid_data,
            #valid_labels=valid_labels,
            test=test_data,
            test_labels=test_labels,
            labels=labels,
            wavelengths=wavelengths,
            layer=exp_layer,
            groups=groups,
            configuration_groups=configuration_groups,
            quantized = False,
            dataset = "Unseen-Configurations" if unseen_configs_cv else "Stratifed-Group",
        )

    @staticmethod
    def _print_group_ids(sample_names: np.ndarray, measurements_per_print: int) -> np.ndarray:
        groups = np.empty(len(sample_names), dtype=int)
        for sample in np.unique(sample_names):
            sample_indices = np.flatnonzero(sample_names == sample)
            groups[sample_indices] = np.arange(len(sample_indices)) // measurements_per_print
        return groups

    @classmethod
    def from_Quantized_experimentConfiguration(
        cls, 
        Q_exp: QuantizedExperiment, 
        train_split: float = 0.66, 
        test_split: float = 0.34,
        exp_layer: int = 0,
        unseen_configs_cv: bool = False,
    ) -> ModelExperiment:

        if abs(train_split + test_split - 1.0) > 1e-5:
            raise ValueError("Train and test splits must sum to 1.0")

        experiment = Q_exp.experiment
        data = Q_exp.values
        wavelengths = experiment.wavelengths

        if exp_layer > 0 and exp_layer <= 4:
            labels = create_layer_labels(experiment.sample_names, exp_layer)
        else:
            labels = experiment.sample_names

        groups = cls._print_group_ids(
            experiment.sample_names, experiment.measurements_per_print
        )
        _, configuration_groups = np.unique(
            experiment.sample_names, return_inverse=True
        )

        if unseen_configs_cv:
            splitter = GroupShuffleSplit(n_splits=1, test_size=test_split, random_state=42)
            train_idx, test_idx = next(splitter.split(data, labels, configuration_groups))
            train_data, test_data = data[train_idx], data[test_idx]
            train_labels, test_labels = labels[train_idx], labels[test_idx]
        else:
            train_idx, test_idx = [], []

            rows_per_print = Q_exp.measurements_per_print
            total_prints = Q_exp.group_total
            buckets = assign_group_buckets(total_prints, test_split)

            for sample in Q_exp.variation_names:
                mask = Q_exp.sample_names == sample
                sample_row_indices = np.where(mask)[0]
                
                for print_idx in range(total_prints):
                    start = print_idx * rows_per_print
                    end = (print_idx + 1) * rows_per_print
                    print_indices = sample_row_indices[start:end]

                    # Assign each print session to train or test
                    if buckets[print_idx] == "train":
                        train_idx.extend(print_indices)
                    else:
                        test_idx.extend(print_indices)

            train_idx = np.array(train_idx)
            test_idx = np.array(test_idx)

            train_data, test_data = data[train_idx], data[test_idx]
            train_labels, test_labels = labels[train_idx], labels[test_idx]

        return cls(
            name=Q_exp.experiment.name + "-" + Q_exp.algorithm,
            data=data,
            train=train_data,
            train_labels=train_labels,
            test=test_data,
            test_labels=test_labels,
            labels=labels,
            wavelengths=wavelengths,
            layer=exp_layer,
            groups=groups,
            configuration_groups=configuration_groups,
            quantized = True,
            dataset = "Unseen-Configurations" if unseen_configs_cv else "Stratifed-Group",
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

    def describe(self, model: ModelExperiment, cross_val: bool) -> str:
        variant = f"-Type:{self.variant}" if self.variant else ""
        return (
            f"{model.name}-{model.layer}-{self.model_name}{variant}-dataset:{model.dataset}:"
            f"Quantized:{model.quantized}-PCA:{self.use_pca}-CV:{cross_val}"
        )

    def attack(self, model: ModelExperiment, cross_val: bool = False) -> dict[str, Any]:
        desc = self.describe(model, cross_val)
        perf_log = f"{model.name}/Algo_train_Perf.csv"
        result = (
            self._cross_validate(model, desc, perf_log)
            if cross_val
            else self._holdout(model, desc, perf_log)
        )
        return {"desc": desc, "model": self.model_name, "variant": self.variant, **result}

    def _fit(self, pipeline: Pipeline, X, y, desc: str, perf_log: str) -> None:
        with PerformanceMonitor(model_name=desc, log_file=perf_log):
            pipeline.fit(X, y)

    def _cross_validate(self, model: ModelExperiment, desc: str, perf_log: str) -> dict[str, Any]:
        data, labels, groups = model.data, model.labels, model.groups
        template = self.build_pipeline()

        fold_train, fold_test = [], []
        if model.dataset == "Unseen-Configurations":
            config_groups = model.configuration_groups
            classes = np.unique(labels)
            groups_per_class = [
                np.unique(config_groups[labels == label]).size for label in classes
            ]
            n_splits = min(5, min(groups_per_class))
            if n_splits < 2:
                raise ValueError(
                    "Configuration-group CV requires at least 2 distinct configurations "
                    "per class"
                )
            splitter = StratifiedGroupKFold(
                n_splits=n_splits, shuffle=True, random_state=42
            )
            splits = splitter.split(data, labels, config_groups)
        else:
            if np.unique(groups).size < 2:
                raise ValueError("LeaveOneGroupOut requires at least 2 unique groups")
            splits = LeaveOneGroupOut().split(data, labels, groups)

        for train_idx, test_idx in splits:
            if model.dataset == "Unseen-Configurations":
                missing_classes = np.setdiff1d(classes, np.unique(labels[train_idx]))
                if missing_classes.size:
                    raise ValueError(
                        "A configuration-group CV training fold is missing class(es): "
                        f"{missing_classes.tolist()}"
                    )
            pipeline = clone(template)  
            self._fit(pipeline, data[train_idx], labels[train_idx], desc, perf_log)
            fold_train.append(label_accuracy(labels[train_idx], pipeline.predict(data[train_idx])))
            fold_test.append(label_accuracy(labels[test_idx], pipeline.predict(data[test_idx])))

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


    def _holdout(self, model: ModelExperiment, desc: str, perf_log: str) -> dict[str, Any]:
        self.pipeline = self.build_pipeline()
        self._fit(self.pipeline, model.train, model.train_labels, desc, perf_log)

        train_acc = float(accuracy_score(model.train_labels, self.pipeline.predict(model.train)))
        #val_acc = float(accuracy_score(model.valid_labels, self.pipeline.predict(model.valid)))
        
        test_preds = self.pipeline.predict(model.test)
        test_acc = float(accuracy_score(model.test_labels, test_preds))

        print(f"Model : {desc}")
        print(f"{self.model_name} Attack Results:")
        print(f"Train Accuracy:      {train_acc:.4f}")
        #print(f"Validation Accuracy: {val_acc:.4f}")
        print(f"Test Accuracy:       {test_acc:.4f}")

        return {
            "mode": "holdout",
            "train_accuracy": train_acc,
            #"validation_accuracy": val_acc,
            "test_accuracy": test_acc,
            "classification_report": classification_report(
                model.test_labels, test_preds, output_dict=True, zero_division=0
            ),
            "confusion_matrix": confusion_matrix(model.test_labels, test_preds).tolist(),
        }
  