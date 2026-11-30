import argparse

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

def build_models(experiment, layers: int = LAYERS) -> list[ModelExperiment]:

    #Q_experiment = StandardDeviationBinner().transform(experiment)

    models = []
    for layer in range(1, layers + 1):
        models.append(ModelExperiment.from_experimentConfiguration(experiment, exp_layer=layer))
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
        DecisionTree_Classifier(use_pca=True),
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
            for cross_val in (False, True):
                try:
                    result = attacker.attack(model, cross_val=cross_val)
                except Exception as exc:  
                    print(f"[FAILED] {type(attacker).__name__} layer={model.layer} cv={cross_val}: {exc}")
                    result = {"model": type(attacker).__name__, "variant": attacker.variant,
                              "mode": "cv" if cross_val else "holdout", "error": repr(exc)}
                records.append({
                    "layer": model.layer,
                    "quantized": model.quantized,
                    "use_pca": attacker.use_pca,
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

    best = best_per_layer(records)
    for key, r in best.items():
        metric = METRICS[r["mode"]]
        print(f"Best {label} [{key}] {metric}={r[metric]:.4f}: {r['model']}"
              f"{'/' + r['variant'] if r.get('variant') else ''} (PCA={r['use_pca']})")

    save_dict_to_json(
        {"experiment": experiment.name, "best_per_layer": best, "results": records},
        f"{experiment.name}/{results_file}",
    )
    return records


def run_linear_attacks(experiment, models=None) -> list[dict]:
    models = models if models is not None else build_models(experiment)
    return _run_and_save(experiment, models, build_linear_attackers(), "linear", "Attack_Results.json")


def run_non_linear_attacks(experiment, models=None) -> list[dict]:
    models = models if models is not None else build_models(experiment)
    return _run_and_save(experiment, models, build_non_linear_attackers(), "non-linear", "NonLinear_Attack_Results.json")


def main():
    parser = argparse.ArgumentParser(description="Run modeling attacks on an experiment directory.")
    parser.add_argument("config", help="Experiment directory (e.g. CMY-4L-P81-EXT)")
    parser.add_argument("--models", choices=("linear", "non-linear", "all"), default="all",
                        help="Which attack family to run (default: all)")
    args = parser.parse_args()

    experiment = ExperimentConfiguration.from_directory(args.config)
    models = build_models(experiment)  

    if args.models == "linear":
        print("Running Linear Models........")
        run_linear_attacks(experiment, models)
    elif args.models == "non-linear":
        print("Running Non Linear Models........")
        run_non_linear_attacks(experiment, models)
    else:
        print("Running All Models........")
        run_linear_attacks(experiment,models)
        run_non_linear_attacks(experiment,models)


if __name__ == "__main__":
    main()
