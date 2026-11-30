from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any
import numpy as np
from scipy import stats
from attack_utils import *

from experiment import ExperimentConfiguration
from quantization import QuantizedExperiment

from sklearn.model_selection import train_test_split
from sklearn.model_selection import LeaveOneGroupOut

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.decomposition import PCA

from sklearn.neighbors import KNeighborsClassifier

from sklearn.naive_bayes import GaussianNB

from sklearn.linear_model import LogisticRegression
from sklearn.linear_model import RidgeClassifier
from sklearn.linear_model import Lasso
from sklearn.linear_model import SGDClassifier

from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from xgboost import XGBClassifier

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

@dataclass
class ModelExperiment:
    name: str
    data: np.ndarray
    train: np.ndarray
    train_labels: np.ndarray
    valid: np.ndarray
    valid_labels: np.ndarray
    test: np.ndarray
    test_labels: np.ndarray
    labels: np.ndarray
    wavelengths: np.ndarray
    layer: int
    groups: np.ndarray
    quantized: bool

    def __post_init__(self) -> None:
        if self.data.ndim != 2:
            raise ValueError("data must be a two-dimensional array")
        if self.labels.ndim != 1:
            raise ValueError("labels must be a one-dimensional array")
        if self.data.shape[0] != len(self.labels):
            raise ValueError("Each data row must have one label")
        if self.data.shape[1] != len(self.wavelengths):
            raise ValueError("Each data column must have one wavelength")
        if self.train.ndim != 2:
            raise ValueError("Training data must be two-dimensional")
        if self.valid.ndim != 2:
            raise ValueError("Validation data must be two-dimensional")
        if self.test.ndim != 2:
            raise ValueError("Test data must be two-dimensional")        

    @classmethod
    def from_experimentConfiguration(
        cls, 
        exp: ExperimentConfiguration, 
        train_split: float = 0.33, 
        valid_split: float = 0.33, 
        test_split: float = 0.34,
        group_by_print: bool = True,
        exp_layer: int = 0
    ) -> ModelExperiment:
  
        # Splits an ExperimentConfiguration into train, validation, and test sets. If group_by_print is True, splits 1:1:1 across the physical print sessions/groups.

        if abs(train_split + valid_split + test_split - 1.0) > 1e-5:
            raise ValueError("Splits must sum to 1.0")

        data = exp.data
        wavelengths = exp.wavelengths
        layer = exp_layer

        if exp_layer > 0 and exp_layer <= 4:
            labels = create_layer_labels(exp.sample_names,exp_layer)
        else:
            labels = exp.sample_names

        if group_by_print:
            train_idx, valid_idx, test_idx = [], [], []
            rows_per_print = exp.measurements_per_print
            total_prints = exp.group_total
            groups = np.zeros(len(data), dtype=int)

            for sample in exp.variation_names:
                mask = exp.sample_names == sample
                sample_row_indices = np.where(mask)[0]
                
                for print_idx in range(total_prints):
                    start = print_idx * rows_per_print
                    end = (print_idx + 1) * rows_per_print
                    print_indices = sample_row_indices[start:end]
                    groups[print_indices] = print_idx

                    # Assign each print session to train, valid, or test based on print index rotation
                    target_bucket = print_idx % 3
                    if target_bucket == 0:
                        train_idx.extend(print_indices)
                    elif target_bucket == 1:
                        valid_idx.extend(print_indices)
                    else:
                        test_idx.extend(print_indices)

            train_idx = np.array(train_idx)
            valid_idx = np.array(valid_idx)
            test_idx = np.array(test_idx)
        else:
            # Random stratified split
            groups = np.zeros(len(data), dtype=int)
            train_val_size = train_split + valid_split
            train_idx, temp_idx = train_test_split(
                np.arange(len(data)), train_size=train_split/train_val_size, stratify=labels, random_state=42
            )
            val_relative = valid_split / (valid_split + test_split)
            valid_rel_idx, test_rel_idx = train_test_split(
                temp_idx, train_size=val_relative, stratify=labels[temp_idx], random_state=42
            )
            valid_idx = valid_rel_idx
            test_idx = test_rel_idx

        return cls(
            name=exp.name,
            data=data,
            train=data[train_idx],
            train_labels=labels[train_idx],
            valid=data[valid_idx],
            valid_labels=labels[valid_idx],
            test=data[test_idx],
            test_labels=labels[test_idx],
            labels=labels,
            wavelengths=wavelengths,
            layer=exp_layer,
            groups=groups,
            quantized = False
        )

    @classmethod
    def from_Quantized_experimentConfiguration(
        cls, 
        Q_exp: QuantizedExperiment, 
        train_split: float = 0.33, 
        valid_split: float = 0.33, 
        test_split: float = 0.34,
        group_by_print: bool = True,
        exp_layer: int = 0
    ) -> ModelExperiment:
  
        # Splits an ExperimentConfiguration into train, validation, and test sets. If group_by_print is True, splits 1:1:1 across the physical print sessions/groups.

        if abs(train_split + valid_split + test_split - 1.0) > 1e-5:
            raise ValueError("Splits must sum to 1.0")

        data = Q_exp.values
        wavelengths = Q_exp.experiment.wavelengths

        if exp_layer > 0 and exp_layer <= 4:
            labels = create_layer_labels(Q_exp.experiment.sample_names,exp_layer)
        else:
            labels = Q_exp.experiment.sample_names

        if group_by_print:
            train_idx, valid_idx, test_idx = [], [], []
            rows_per_print = Q_exp.experiment.measurements_per_print
            total_prints = Q_exp.experiment.group_total
            groups = np.zeros(len(data), dtype=int)

            for sample in Q_exp.experiment.variation_names:
                mask = Q_exp.experiment.sample_names == sample
                sample_row_indices = np.where(mask)[0]
                
                for print_idx in range(total_prints):
                    start = print_idx * rows_per_print
                    end = (print_idx + 1) * rows_per_print
                    print_indices = sample_row_indices[start:end]
                    groups[print_indices] = print_idx

                    # Assign each print session to train, valid, or test based on print index rotation
                    target_bucket = print_idx % 3
                    if target_bucket == 0:
                        train_idx.extend(print_indices)
                    elif target_bucket == 1:
                        valid_idx.extend(print_indices)
                    else:
                        test_idx.extend(print_indices)

            train_idx = np.array(train_idx)
            valid_idx = np.array(valid_idx)
            test_idx = np.array(test_idx)
        else:
            # Random stratified split
            groups = np.zeros(len(data), dtype=int)
            train_val_size = train_split + valid_split
            train_idx, temp_idx = train_test_split(
                np.arange(len(data)), train_size=train_split/train_val_size, stratify=labels, random_state=42
            )
            val_relative = valid_split / (valid_split + test_split)
            valid_rel_idx, test_rel_idx = train_test_split(
                temp_idx, train_size=val_relative, stratify=labels[temp_idx], random_state=42
            )
            valid_idx = valid_rel_idx
            test_idx = test_rel_idx

        return cls(
            name=Q_exp.experiment.name + "-" + Q_exp.algorithm,
            data=data,
            train=data[train_idx],
            train_labels=labels[train_idx],
            valid=data[valid_idx],
            valid_labels=labels[valid_idx],
            test=data[test_idx],
            test_labels=labels[test_idx],
            labels=labels,
            wavelengths=wavelengths,
            layer=exp_layer,
            groups=groups,
            quantized = True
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
        steps = [("scaler", StandardScaler())]
        if self.use_pca:
            steps.append(("pca", PCA(n_components=self.n_components)))
        steps.append(self.build_estimator())
        return Pipeline(steps)

    def describe(self, model: ModelExperiment, cross_val: bool) -> str:
        variant = f"-Type:{self.variant}" if self.variant else ""
        return (
            f"{model.name}-{model.layer}-{self.model_name}{variant}"
            f"-Quantized:{model.quantized}-PCA:{self.use_pca}-CV:{cross_val}"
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
        for train_idx, test_idx in LeaveOneGroupOut().split(data, labels, groups):
            pipeline = clone(template)  
            self._fit(pipeline, data[train_idx], labels[train_idx], desc, perf_log)
            fold_train.append(float(accuracy_score(labels[train_idx], pipeline.predict(data[train_idx]))))
            fold_test.append(float(accuracy_score(labels[test_idx], pipeline.predict(data[test_idx]))))

        max_acc = float(np.max(fold_test)) if fold_test else 0.0
        mean_train = float(np.mean(fold_train)) if fold_train else 0.0
        mean_test = float(np.mean(fold_test)) if fold_test else 0.0

        print(f"Model : {desc}")
        print(f"{self.model_name} Attack Results:")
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
        val_acc = float(accuracy_score(model.valid_labels, self.pipeline.predict(model.valid)))
        test_preds = self.pipeline.predict(model.test)
        test_acc = float(accuracy_score(model.test_labels, test_preds))

        print(f"Model : {desc}")
        print(f"{self.model_name} Attack Results:")
        print(f"Train Accuracy:      {train_acc:.4f}")
        print(f"Validation Accuracy: {val_acc:.4f}")
        print(f"Test Accuracy:       {test_acc:.4f}")

        return {
            "mode": "holdout",
            "train_accuracy": train_acc,
            "validation_accuracy": val_acc,
            "test_accuracy": test_acc,
            "classification_report": classification_report(
                model.test_labels, test_preds, output_dict=True, zero_division=0
            ),
            "confusion_matrix": confusion_matrix(model.test_labels, test_preds).tolist(),
        }