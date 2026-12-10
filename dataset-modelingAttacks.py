import json
import sys

from AttackModel import ModelExperiment
from LinearAttackModels import *
from NonLinearAttackModels import *
from experiment import ExperimentConfiguration
from quantization import StandardDeviationBinner
from utils import save_dict_to_json
import warnings

LAYERS = 4

warnings.filterwarnings('ignore')

METRICS = {"holdout": "test_accuracy", "cv": "mean_accuracy"}

RESULTS_DIR = "Mod_Attack_Results"  # all attack result JSONs are saved here


def build_models(
    experiment,
    layers: int = LAYERS,
    include_unseen_configs_cv: bool = True,
) -> list[ModelExperiment]:

    #Q_experiment = StandardDeviationBinner().transform(experiment)

    models = []
    for layer in range(1, layers + 1):
        models.append(ModelExperiment.from_experimentConfiguration(
            experiment, exp_layer=layer
        ))
        if include_unseen_configs_cv:
            models.append(ModelExperiment.from_experimentConfiguration(
                experiment,
                exp_layer=layer,
                unseen_configs_cv=True,
            ))
            #models.append(ModelExperiment.from_Quantized_experimentConfiguration(Q_exp=Q_experiment, exp_layer=layer))
    return models


def build_class_model(experiment, exp_layer: int = 0) -> list[ModelExperiment]:
    # exp_layer 0: every configuration is its own class, (N,) labels
    return [ModelExperiment.from_experimentConfiguration(experiment, exp_layer=exp_layer)]


def build_vector_model(experiment, exp_layer: int = 5) -> list[ModelExperiment]:
    # exp_layer > 4: (N, 4) vector labels, for models with vector outputs (e.g. neural networks)
    return [ModelExperiment.from_experimentConfiguration(experiment, exp_layer=exp_layer)]


def build_linear_attackers(pca: bool = True):

    attackers = [
        NaiveBayes_Classifier(use_pca=pca),
        LogisticRegression_classifier(use_pca=pca),
        RidgeClassifier_Model(use_pca=pca),
        LinearSVC_Classifier(use_pca=pca),
        LDA_classifier(use_pca=pca),
    ]
    attackers += [SGD_Classifier(use_pca=pca, algo=variant) for variant in SGD_VARIANTS]
    return attackers


def build_non_linear_attackers(pca: bool = True):

    attackers = [SVC_Classifier(kernel=kernel, use_pca=pca) for kernel in SVC_KERNELS]
    attackers += [
        KNN_Classifier(use_pca=pca),
        DecisionTree_Classifier(use_pca=pca),
        RandomForest_Classifier(use_pca=pca),
        ExtraTrees_Classifier(use_pca=pca),
        GradientBoosting_Classifier(use_pca=pca),
        XGBoost_Classifier(use_pca=pca),
        LightGBM_Classifier(use_pca=pca),
        CatBoost_Classifier(use_pca=pca),
        QDA_Classifier(use_pca=pca),
    ]
    return attackers

def run_attacks(models, attackers) -> list[dict]:

    records = []
    for model in models:
        for attacker in attackers:
                try:
                    result = attacker.attack(model, cross_val=True)
                except Exception as exc:  
                    print(f"[FAILED] {type(attacker).__name__} layer={model.layer} dataset={model.dataset}: {exc}")
                    result = {"model": type(attacker).__name__, "variant": attacker.variant,
                              "mode": "cv", "dataset": model.dataset, "error": repr(exc)}
                records.append({
                    "layer": model.layer,
                    "quantized": model.quantized,
                    "use_pca": attacker.use_pca,
                    "dataset": model.dataset,
                    **result,
                })
    return records


def best_per_layer(records: list[dict]) -> dict[str, dict]:

    best = {}
    for r in records:
        metric = METRICS.get(r.get("mode"))
        if metric is None or metric not in r:  # skips failed runs
            continue
        key = f"layer{r['layer']}-{'quantized' if r['quantized'] else 'raw'}-{r['mode']}"
        if key not in best or r[metric] > best[key][metric]:
            best[key] = r
    return dict(sorted(best.items()))


def _run_and_save(experiment, models, attackers, label: str, results_file: str) -> list[dict]:

    records = run_attacks(models, attackers)
    output_modes = {
        "Stratifed-Group": "GroupCV",
        "Unseen-Configurations": "unseen_configs_cv",
    }

    for dataset, suffix in output_modes.items():
        mode_records = [record for record in records if record["dataset"] == dataset]
        if not mode_records:
            continue

        best = best_per_layer(mode_records)
        for key, result in best.items():
            metric = METRICS[result["mode"]]
            print(f"Best {label} [{dataset} - {key}] {metric}={result[metric]:.4f}: {result['model']}"
                  f"{'/' + result['variant'] if result.get('variant') else ''} (PCA={result['use_pca']})")

        save_dict_to_json(
            {"experiment": experiment.name, "best_per_layer": best, "results": mode_records},
            f"{experiment.name}/{RESULTS_DIR}/{results_file}_{suffix}.json",
        )
    return records


def run_linear_attacks(experiment, results_file: str = "Linear_Attack_Results", use_pca: bool = True, models=None) -> list[dict]:
    models = models if models is not None else build_models(experiment)
    return _run_and_save(experiment, models, build_linear_attackers(use_pca), "linear", results_file)


def run_non_linear_attacks(experiment, results_file: str = "NonLinear_Attack_Results", use_pca: bool = True, models=None) -> list[dict]:
    models = models if models is not None else build_models(experiment)
    return _run_and_save(experiment, models, build_non_linear_attackers(use_pca), "non-linear", results_file)

def attacker_from_record(record: dict):
    # Rebuild an attacker from a saved result record (model name, variant, use_pca)
    cls = globals()[record["model"]]
    kwargs = {"use_pca": record["use_pca"]}
    if cls is SGD_Classifier:
        kwargs["algo"] = record["variant"]
    elif cls is SVC_Classifier:
        kwargs["kernel"] = record["variant"]
    return cls(**kwargs)


def build_best_attackers(experiment, results_files=("Linear_Attack_Results", "NonLinear_Attack_Results")):
    # Unique best attackers per layer (Stratified-Group CV) from the saved layer results
    seen, attackers = set(), []
    for results_file in results_files:
        with open(f"{experiment.name}/{RESULTS_DIR}/{results_file}_GroupCV.json") as fh:
            best = json.load(fh)["best_per_layer"]
        for record in best.values():
            key = (record["model"], record.get("variant"), record["use_pca"])
            if key not in seen:
                seen.add(key)
                attackers.append(attacker_from_record(record))
    return attackers


def run_best_class_attacks(experiment, results_file: str = "Best_Attack_Results_Class") -> list[dict]:
    # Full-key (81-class) recovery using only the best attackers found for the layer models
    attackers = build_best_attackers(experiment)
    return _run_and_save(experiment, build_class_model(experiment), attackers, "best-class", results_file)


def run_neural_attacks(experiment, results_file: str = "Neural_Attack_Results") -> list[dict]:
    # Placeholder: neural network with vector outputs on (N, 4) vector labels
    raise NotImplementedError("Neural network attacker not implemented yet")


def main():

    config = sys.argv[1] if len(sys.argv) > 1 else exit(1)
    model_type = sys.argv[2].lower() if len(sys.argv) > 2 else "all"

    if model_type == "best-class":
        print("Running best layer attackers on class model........")
        run_best_class_attacks(ExperimentConfiguration.from_directory(config))
        return

    if model_type == "neural":
        print("Running Neural Network Models........")
        run_neural_attacks(ExperimentConfiguration.from_directory(config))
        return

    # layer models by default; class labels only via best-class; vector labels only for neural networks
    experiment = ExperimentConfiguration.from_directory(config)
    suffix = ""
    use_pca = not (len(sys.argv) > 3 and sys.argv[3].lower() == "nopca")
    if not use_pca:
        suffix += "_NoPCA"
    lin_file = f"Linear_Attack_Results{suffix}"
    nonlin_file = f"NonLinear_Attack_Results{suffix}"

    if model_type.lower() == "linear":
        print("Running Linear Models........")
        run_linear_attacks(experiment, lin_file, use_pca)
    elif model_type.lower() == "non-linear" or model_type == "nonlinear" :
        print("Running Non-Linear Models........")
        run_non_linear_attacks(experiment, nonlin_file, use_pca)
    else:
        print("Running All Models........")
        run_linear_attacks(experiment, lin_file, use_pca)
        run_non_linear_attacks(experiment, nonlin_file, use_pca)


if __name__ == "__main__":
    main()
