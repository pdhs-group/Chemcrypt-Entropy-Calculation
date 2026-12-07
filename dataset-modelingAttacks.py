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


def build_linear_attackers():

    attackers = [
        NaiveBayes_Classifier(use_pca=True),
        LogisticRegression_classifier(use_pca=True),
        RidgeClassifier_Model(use_pca=True),
        LinearSVC_Classifier(use_pca=True),
        LDA_classifier(use_pca=True),
    ]
    attackers += [SGD_Classifier(use_pca=True, algo=variant) for variant in SGD_VARIANTS]
    return attackers


def build_non_linear_attackers():

    attackers = [SVC_Classifier(kernel=kernel, use_pca=True) for kernel in SVC_KERNELS]
    attackers += [
        KNN_Classifier(use_pca=True),
        DecisionTree_Classifier(use_pca=True,max_depth=5),
        RandomForest_Classifier(use_pca=True),
        ExtraTrees_Classifier(use_pca=True),
        GradientBoosting_Classifier(use_pca=True),
        XGBoost_Classifier(use_pca=True),
        LightGBM_Classifier(use_pca=True),
        CatBoost_Classifier(use_pca=True),
        QDA_Classifier(use_pca=True),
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
            f"{experiment.name}/{results_file}_{suffix}.json",
        )
    return records


def run_linear_attacks(experiment, models=None) -> list[dict]:
    models = models if models is not None else build_models(experiment)
    return _run_and_save(experiment, models, build_linear_attackers(), "linear", "Linear_Attack_Results")


def run_non_linear_attacks(experiment, models=None) -> list[dict]:
    models = models if models is not None else build_models(experiment)
    return _run_and_save(experiment, models, build_non_linear_attackers(), "non-linear", "NonLinear_Attack_Results")

def main():

    config = sys.argv[1] if len(sys.argv) > 1 else exit(1)
    model_type = sys.argv[2].lower() if len(sys.argv) > 2 else "all"

    experiment = ExperimentConfiguration.from_directory(config)
    models = build_models(experiment)  

    if model_type.lower() == "linear":
        print("Running Linear Models........")
        run_linear_attacks(experiment, models)
    elif model_type.lower() == "non-linear" or model_type == "nonlinear" :
        print("Running Non-Linear Models........")
        run_non_linear_attacks(experiment, models)
    else:
        print("Running All Models........")
        run_linear_attacks(experiment,models)
        run_non_linear_attacks(experiment,models)


if __name__ == "__main__":
    main()
