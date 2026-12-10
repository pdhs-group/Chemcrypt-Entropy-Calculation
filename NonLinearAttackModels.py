from AttackModel import AttackModel

from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

__all__ = [
    "SVC_Classifier",
    "KNN_Classifier",
    "DecisionTree_Classifier",
    "RandomForest_Classifier",
    "ExtraTrees_Classifier",
    "GradientBoosting_Classifier",
    "XGBoost_Classifier",
    "LightGBM_Classifier",
    "CatBoost_Classifier",
    "QDA_Classifier",
    "SVC_KERNELS",
]


SVC_KERNELS = ("rbf", "poly", "sigmoid")
DEPTH = 5


class SVC_Classifier(AttackModel):
    def __init__(self, kernel: str = "rbf", use_pca: bool = True, n_components: int = 10, C: float = 1.0):
        kernel = kernel.lower()
        if kernel not in SVC_KERNELS:
            raise ValueError(f"Unknown SVC kernel '{kernel}'. Choose from {SVC_KERNELS}")
        self.kernel = kernel
        self.variant = kernel
        self.use_pca = use_pca
        self.n_components = n_components
        self.C = C
        self.pipeline = None

    def build_estimator(self):
        return "svc", SVC(kernel=self.kernel, C=self.C, random_state=self.random_state)


class KNN_Classifier(AttackModel):
    def __init__(self, n_neighbors: int = 3, use_pca: bool = True, n_components: int = 10):
        self.n_neighbors = n_neighbors
        self.use_pca = use_pca
        self.n_components = n_components
        self.pipeline = None

    def build_estimator(self):
        return "knn", KNeighborsClassifier(n_neighbors=self.n_neighbors)


class DecisionTree_Classifier(AttackModel):
    def __init__(self, use_pca: bool = True, n_components: int = 10, max_depth: int | None = DEPTH):
        self.use_pca = use_pca
        self.n_components = n_components
        self.max_depth = max_depth
        self.pipeline = None

    def build_estimator(self):
        return "decision_tree", DecisionTreeClassifier(max_depth=self.max_depth, random_state=self.random_state)


class RandomForest_Classifier(AttackModel):
    def __init__(self, use_pca: bool = True, n_components: int = 10, n_estimators: int = 10, max_depth: int | None = DEPTH):
        self.use_pca = use_pca
        self.n_components = n_components
        self.n_estimators = n_estimators
        self.pipeline = None
        self.max_depth = max_depth

    def build_estimator(self):
        return "random_forest", RandomForestClassifier(
            n_estimators=self.n_estimators, random_state=self.random_state, n_jobs=-1, max_depth=self.max_depth
        )


class ExtraTrees_Classifier(AttackModel):
    def __init__(self, use_pca: bool = True, n_components: int = 10, n_estimators: int = 50, max_depth: int | None = DEPTH):
        self.use_pca = use_pca
        self.n_components = n_components
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.pipeline = None

    def build_estimator(self):
        return "extra_trees", ExtraTreesClassifier(
            n_estimators=self.n_estimators, random_state=self.random_state, n_jobs=-1, max_depth=self.max_depth
        )


class GradientBoosting_Classifier(AttackModel):
    def __init__(self, use_pca: bool = True, n_components: int = 10, n_estimators: int = 10, learning_rate: float = 0.01, max_depth: int | None = DEPTH):
        self.use_pca = use_pca
        self.n_components = n_components
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.pipeline = None

    def build_estimator(self):
        return "gradient_boosting", GradientBoostingClassifier(
            n_estimators=self.n_estimators, learning_rate=self.learning_rate, random_state=self.random_state, max_depth=self.max_depth
            )


class XGBoost_Classifier(AttackModel):
    def __init__(self, use_pca: bool = True, n_components: int = 10, n_estimators: int = 10, learning_rate: float = 0.1):
        self.use_pca = use_pca
        self.n_components = n_components
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.pipeline = None

    def build_estimator(self):
        return "xgboost", XGBClassifier(
            n_estimators=self.n_estimators, learning_rate=self.learning_rate,
            random_state=self.random_state, eval_metric="mlogloss", verbosity=0
        )


class LightGBM_Classifier(AttackModel):
    def __init__(self, use_pca: bool = True, n_components: int = 10, n_estimators: int = 10, learning_rate: float = 0.1, max_depth: int | None = DEPTH):
        self.use_pca = use_pca
        self.n_components = n_components
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.pipeline = None

    def build_estimator(self):
        return "lightgbm", LGBMClassifier(
            n_estimators=self.n_estimators, learning_rate=self.learning_rate,
            random_state=self.random_state, verbose=-1,max_depth=self.max_depth
        )


class CatBoost_Classifier(AttackModel):
    def __init__(self, use_pca: bool = True, n_components: int = 10, iterations: int = 50, learning_rate: float = 0.1, max_depth: int | None = DEPTH):
        self.use_pca = use_pca
        self.n_components = n_components
        self.iterations = iterations
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.pipeline = None

    def build_estimator(self):
        # allow_writing_files=False stops CatBoost creating a catboost_info/ directory
        return "catboost", CatBoostClassifier(
            iterations=self.iterations, learning_rate=self.learning_rate,
            random_seed=self.random_state, verbose=0, allow_writing_files=False,max_depth=self.max_depth
        )


class QDA_Classifier(AttackModel):
    # QDA fits one covariance matrix per class, so it needs far more samples than features.
    # Keep use_pca=True and a small n_components; reg_param shrinks the covariances.
    def __init__(self, use_pca: bool = True, n_components: int = 10, reg_param: float = 0.0):
        self.use_pca = use_pca
        self.n_components = n_components
        self.reg_param = reg_param
        self.pipeline = None

    def build_estimator(self):
        return "qda", QuadraticDiscriminantAnalysis(reg_param=self.reg_param)
