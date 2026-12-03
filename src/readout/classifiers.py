"""Binary preparation-label classifiers and the Qolab IQ calibration rule."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.stats import multivariate_normal
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.cluster import KMeans
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import GridSearchCV
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC

from .preprocessing import IQScaler, project_iq

BASELINE = "M0 Qolab"
GMM_MODELS = tuple(f"M3 GMM {kind} {prior}" for kind in ("spherical", "diag", "tied", "full")
                   for prior in ("equal", "fitted"))
MODELS = (BASELINE, "M1 optimized threshold", "M2 k-means", *GMM_MODELS,
          "M4 LDA", "M5 QDA", "M6 logistic", "M7 linear SVM", "M7 RBF SVM",
          "M8 MLP", "M9 prep-aware GMM")


def _centroid_angle(X, y):
    ground, excited = X[y == 0].mean(axis=0), X[y == 1].mean(axis=0)
    return np.arctan2(excited[1] - ground[1], ground[0] - excited[0])


class QolabThreshold(ClassifierMixin, BaseEstimator):
    """Qolab projection and threshold from 07_iq_blobs' fit_raw_data utility.

    The original uses centroid alignment and a Nelder–Mead search initialized
    at the midpoint of the projected means. Here each qubit is fit separately.
    Exact threshold ties are predicted as ground, as in a strict > comparison.
    The archived confusion code omits equal values; neither archive has ties.
    """

    def __init__(self, angle_rad=None, threshold_v=None):
        self.angle_rad = angle_rad
        self.threshold_v = threshold_v

    @classmethod
    def from_calibration(cls, calibration):
        model = cls(calibration.angle_rad, calibration.ge_threshold_v)
        model.angle_rad_ = calibration.angle_rad
        model.threshold_v_ = calibration.ge_threshold_v
        model.rus_threshold_v_ = calibration.rus_threshold_v
        model.classes_ = np.array([0, 1])
        return model

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y)
        self.classes_ = np.array([0, 1])
        self.angle_rad_ = _centroid_angle(X, y)
        z = project_iq(X, self.angle_rad_)
        if z[y == 0].mean() > z[y == 1].mean():
            self.angle_rad_ += np.pi
            z = project_iq(X, self.angle_rad_)
        g, e = z[y == 0], z[y == 1]
        counts, edges = np.histogram(g, bins=100)
        self.rus_threshold_v_ = float(edges[1:][counts.argmax()])

        def false_detections(threshold):
            if g.mean() < e.mean():
                return np.count_nonzero(g > threshold) + np.count_nonzero(e < threshold)
            return np.count_nonzero(g < threshold) + np.count_nonzero(e > threshold)

        fit = minimize(false_detections, [(g.mean() + e.mean()) / 2], method="Nelder-Mead")
        self.threshold_v_ = float(fit.x[0])
        self.converged_ = bool(fit.success)
        return self

    def decision_function(self, X):
        return project_iq(X, self.angle_rad_) - self.threshold_v_

    def predict(self, X):
        return (self.decision_function(X) > 0).astype(int)


class OptimizedThreshold(QolabThreshold):
    """Search rotation angles and the exact best empirical threshold per angle."""

    def __init__(self, angle_step_deg=5):
        self.angle_step_deg = angle_step_deg

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y)
        self.classes_ = np.array([0, 1])
        origin = _centroid_angle(X, y)
        if not np.isfinite(self.angle_step_deg) or not 0 < self.angle_step_deg <= 180:
            raise ValueError("Angle search increment must be in (0, 180] degrees.")
        offsets = np.arange(-180, 180, self.angle_step_deg)
        offsets = offsets[np.argsort(np.abs(offsets), kind="stable")]
        best = -np.inf
        for angle in origin + np.deg2rad(offsets):
            z = project_iq(X, angle)
            order = np.argsort(z, kind="stable")
            values, labels = z[order], y[order]
            g = np.r_[0, np.cumsum(labels == 0)] / np.count_nonzero(y == 0)
            e = np.r_[0, np.cumsum(labels == 1)] / np.count_nonzero(y == 1)
            quality = (g + 1 - e) / 2
            quality[1:-1][values[:-1] == values[1:]] = -np.inf
            cut = int(quality.argmax())
            if quality[cut] > best + 1e-14:
                best = quality[cut]
                self.angle_rad_ = float(angle)
                if cut == 0:
                    self.threshold_v_ = np.nextafter(values[0], -np.inf)
                elif cut == len(values):
                    self.threshold_v_ = values[-1]
                else:
                    self.threshold_v_ = (values[cut - 1] + values[cut]) / 2
        return self


def map_clusters(clusters, prep_labels):
    """Map clusters to states by training balanced accuracy, with deterministic ties."""
    clusters, labels = np.asarray(clusters), np.asarray(prep_labels)
    if not np.array_equal(np.unique(labels), [0, 1]) or not np.isin(clusters, [0, 1]).all():
        raise ValueError("Cluster mapping requires binary clusters and both training preparations.")
    direct = sum(np.mean(clusters[labels == level] == level) for level in (0, 1))
    return np.array([0, 1] if direct >= 1 else [1, 0])


class MappedKMeans(ClassifierMixin, BaseEstimator):
    def __init__(self, seed=763):
        self.seed = seed

    def fit(self, X, y):
        self.scaler_ = IQScaler().fit(X)
        z = self.scaler_.transform(X)
        self.model_ = KMeans(n_clusters=2, n_init=10, random_state=self.seed).fit(z)
        self.mapping_ = map_clusters(self.model_.labels_, y)
        self.classes_ = np.array([0, 1])
        return self

    def decision_function(self, X):
        d = self.model_.transform(self.scaler_.transform(X))[:, np.argsort(self.mapping_)]
        return d[:, 0]**2 - d[:, 1]**2

    def predict(self, X):
        return self.mapping_[self.model_.predict(self.scaler_.transform(X))]


def _component_log_density(X, means, covariances):
    return np.column_stack([
        multivariate_normal.logpdf(X, mean=mean, cov=cov)
        for mean, cov in zip(means, covariances)
    ])


class MappedGMM(ClassifierMixin, BaseEstimator):
    def __init__(self, covariance_type="full", prior="equal", seed=763):
        self.covariance_type = covariance_type
        self.prior = prior
        self.seed = seed

    def fit(self, X, y):
        self.scaler_ = IQScaler().fit(X)
        z = self.scaler_.transform(X)
        self.model_ = GaussianMixture(
            n_components=2, covariance_type=self.covariance_type,
            n_init=4, reg_covar=1e-6, random_state=self.seed,
        ).fit(z)
        self.mapping_ = map_clusters(self.model_.predict(z), y)
        covariances = self.model_.covariances_
        if self.covariance_type == "spherical":
            covariances = covariances[:, None, None] * np.eye(2)
        elif self.covariance_type == "diag":
            covariances = np.array([np.diag(cov) for cov in covariances])
        elif self.covariance_type == "tied":
            covariances = np.repeat(covariances[None], 2, axis=0)
        self.covariances_ = covariances
        self.classes_ = np.array([0, 1])
        self.converged_ = self.model_.converged_
        return self

    def _log_joint(self, X):
        densities = _component_log_density(self.scaler_.transform(X), self.model_.means_, self.covariances_)
        if self.prior == "fitted":
            densities += np.log(self.model_.weights_)
        elif self.prior != "equal":
            raise ValueError("Choose equal or fitted priors.")
        return densities[:, np.argsort(self.mapping_)]

    def decision_function(self, X):
        joint = self._log_joint(X)
        return joint[:, 1] - joint[:, 0]

    def predict_proba(self, X):
        joint = self._log_joint(X)
        return np.exp(joint - logsumexp(joint, axis=1, keepdims=True))

    def predict(self, X):
        return self._log_joint(X).argmax(axis=1)


class PreparationAwareGMM(ClassifierMixin, BaseEstimator):
    """Exploratory two-component, two-preparation constrained EM model.

    Each preparation's majority state is anchored to its intended component.
    At prediction time, mix the likelihoods with equal latent-state priors.
    """

    def __init__(self, max_contamination=0.49, reg_covar=1e-5, tol=1e-7, max_iter=500):
        self.max_contamination = max_contamination
        self.reg_covar = reg_covar
        self.tol = tol
        self.max_iter = max_iter

    def fit(self, X, y):
        if not 0 < self.max_contamination < 0.5 or self.reg_covar <= 0 or self.max_iter < 1:
            raise ValueError("EM requires majority-state constraints, positive regularization and iterations.")
        self.scaler_ = IQScaler().fit(X)
        z, y = self.scaler_.transform(X), np.asarray(y)
        self.classes_ = np.array([0, 1])
        self.means_ = np.array([z[y == level].mean(axis=0) for level in self.classes_])
        self.covariances_ = np.array([
            np.cov(z[y == level], rowvar=False) + self.reg_covar * np.eye(2) for level in self.classes_
        ])
        self.contamination_ = np.full(2, min(0.05, self.max_contamination))
        self.log_likelihood_history_ = [self._expectation(z, y)[1]]
        self.converged_ = False
        for step in range(1, self.max_iter + 1):
            responsibility, _ = self._expectation(z, y)
            mass = responsibility.sum(axis=0)
            self.means_ = (responsibility.T @ z) / mass[:, None]
            for level in self.classes_:
                centered = z - self.means_[level]
                cov = (centered.T * responsibility[:, level]) @ centered / mass[level]
                values, vectors = np.linalg.eigh(cov)
                self.covariances_[level] = (vectors * np.maximum(values, self.reg_covar)) @ vectors.T
                self.contamination_[level] = np.clip(
                    responsibility[y == level, 1 - level].mean(), 1e-8, self.max_contamination)
            _, likelihood = self._expectation(z, y)
            change = likelihood - self.log_likelihood_history_[-1]
            self.log_likelihood_history_.append(likelihood)
            if abs(change) <= self.tol * len(y):
                self.converged_ = change >= -self.tol * len(y)
                break
        self.n_iter_ = step
        return self

    def _expectation(self, z, y):
        eps_g, eps_e = self.contamination_
        weights = np.array([[1 - eps_g, eps_g], [eps_e, 1 - eps_e]])
        joint = self._densities(z) + np.log(weights[y])
        normalizer = logsumexp(joint, axis=1, keepdims=True)
        return np.exp(joint - normalizer), float(normalizer.sum())

    def _densities(self, z):
        return _component_log_density(z, self.means_, self.covariances_)

    def decision_function(self, X):
        joint = self._densities(self.scaler_.transform(X))
        return joint[:, 1] - joint[:, 0]

    def predict_proba(self, X):
        joint = self._densities(self.scaler_.transform(X))
        return np.exp(joint - logsumexp(joint, axis=1, keepdims=True))

    def predict(self, X):
        return (self.decision_function(X) > 0).astype(int)


def make_classifier(name, *, seed=763, inner_cv=3, qda_regularization=0.02):
    if name == BASELINE:
        return QolabThreshold()
    if name == "M1 optimized threshold":
        return OptimizedThreshold()
    if name == "M2 k-means":
        return MappedKMeans(seed)
    if name in GMM_MODELS:
        _, _, cov_type, prior = name.split()
        return MappedGMM(cov_type, prior, seed)
    if name == "M9 prep-aware GMM":
        return PreparationAwareGMM()
    if name in ("M7 linear SVM", "M7 RBF SVM"):
        kernel = "linear" if name == "M7 linear SVM" else "rbf"
        model = make_pipeline(IQScaler("standard"), SVC(kernel=kernel))
        grid = {"svc__C": [0.1, 1, 10]}
        if kernel == "rbf":
            grid["svc__gamma"] = [0.1, 0.5, 2]
        return GridSearchCV(model, grid, scoring="balanced_accuracy", cv=inner_cv, error_score="raise")
    choices = {
        "M4 LDA": LinearDiscriminantAnalysis(),
        "M5 QDA": QuadraticDiscriminantAnalysis(reg_param=qda_regularization),
        "M6 logistic": LogisticRegression(random_state=seed),
        "M8 MLP": MLPClassifier(hidden_layer_sizes=(8,), solver="lbfgs", alpha=0.1,
                                max_iter=600, random_state=seed),
    }
    return make_pipeline(IQScaler("standard"), choices[name])
