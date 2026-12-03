from AttackModel import AttackModel, ModelExperiment

from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression, RidgeClassifier, SGDClassifier
from sklearn.svm import LinearSVC
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

__all__ = [
    "LogisticRegression_classifier",
    "NaiveBayes_Classifier",
    "RidgeClassifier_Model",
    "LinearSVC_Classifier",
    "SGD_Classifier",
    "LDA_classifier",
    "SGD_VARIANTS",
]

SGD_VARIANTS = ("log_reg", "ridge", "lasso", "elasticnet", "lin_svm", "perceptron", "pass_ag")

class LogisticRegression_classifier(AttackModel):
    def __init__(self, use_pca: bool = True, n_components: int = 10, max_iter: int = 1000):
        self.use_pca = use_pca
        self.n_components = n_components
        self.max_iter = max_iter
        self.pipeline = None

    def build_estimator(self):
        return "logistic_regression", LogisticRegression(max_iter=self.max_iter)


class NaiveBayes_Classifier(AttackModel):
    def __init__(self, use_pca: bool = True, n_components: int = 10):
        self.use_pca = use_pca
        self.n_components = n_components
        self.pipeline = None

    def build_estimator(self):
        return "naive_bayes", GaussianNB()


class RidgeClassifier_Model(AttackModel):
    def __init__(self, use_pca: bool = True, n_components: int = 10, alpha: float = 1.0):
        self.use_pca = use_pca
        self.n_components = n_components
        self.alpha = alpha
        self.pipeline = None

    def build_estimator(self):
        return "ridge", RidgeClassifier(alpha=self.alpha)


class LinearSVC_Classifier(AttackModel):
    def __init__(self, use_pca: bool = False, n_components: int = 10, max_itr: int = 5000):
        self.use_pca = use_pca
        self.n_components = n_components
        self.max_itr = max_itr
        self.pipeline = None

    def build_estimator(self):
        return "linear_svc", LinearSVC(max_iter=self.max_itr, random_state=self.random_state)





class SGD_Classifier(AttackModel):
    def __init__(self, use_pca: bool = True, n_components: int = 10, alpha: float = 1.0, algo: str = "lin_svm"):
        algo = algo.lower()
        if algo not in SGD_VARIANTS:
            raise ValueError(f"Unknown SGD algo '{algo}'. Choose from {SGD_VARIANTS}")
        self.use_pca = use_pca
        self.n_components = n_components
        self.alpha = alpha
        self.algo = algo
        self.variant = algo
        self.pipeline = None

    def build_estimator(self):
        rs = self.random_state
        match self.algo:
            case "log_reg":
                clf = SGDClassifier(loss="log_loss", penalty="l2", alpha=self.alpha, random_state=rs, max_iter=5000)
            case "ridge":
                clf = SGDClassifier(loss="squared_error", penalty="l2", alpha=self.alpha, random_state=rs, max_iter=5000)
            case "lasso":
                clf = SGDClassifier(penalty="l1", alpha=self.alpha, random_state=rs, max_iter=5000)
            case "elasticnet":
                clf = SGDClassifier(loss="log_loss", penalty="elasticnet", l1_ratio=0.2, alpha=self.alpha, random_state=rs, max_iter=5000)
            case "lin_svm":
                clf = SGDClassifier(loss="hinge", penalty="l2", alpha=self.alpha, random_state=rs, max_iter=5000)
            case "perceptron":
                clf = SGDClassifier(loss="perceptron", eta0=1.0, learning_rate="constant", penalty=None, random_state=rs, max_iter=5000)
            case "pass_ag":
                clf = SGDClassifier(loss="hinge", penalty=None, learning_rate="pa1", eta0=1.0, random_state=rs, max_iter=5000)
        return "sgd", clf


class LDA_classifier(AttackModel):
    def __init__(self, use_pca: bool = False, n_components: int = 10):
        self.use_pca = use_pca
        self.n_components = n_components
        self.pipeline = None

    def build_estimator(self):
        return "lda", LinearDiscriminantAnalysis()
