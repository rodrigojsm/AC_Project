"""
Comparison of all the classification models (Diabetes Risk Prediction).

Generates the figures and tables that compare the classifiers and saves them in outputs/final_results/:

  Tables (CSV)
    models.csv                     feature set and hyperparameters of every model
    cv_runs.csv                    every metric for every model in every cross-validation run (5 folds x 3 repeats)
    cv_summary.csv                 mean, std, median and IQR of each metric over the 15 runs
    holdout_metrics.csv            metrics on the validation and on the test set
    sensitivity_per_class.csv      sensitivity of each class (Low, Moderate, High) on the test set

  Figures (PNG)
    cv_boxplots                    distribution of each metric over the 15 cross-validation runs (median / IQR)
    cv_summary_heatmap             mean +/- std of every metric, models x metrics
    f1_cv_validation_test          F1 in cross-validation, validation and test (generalization check)
    test_confusion_matrices        confusion matrix of every model on the test set
    test_roc_curves                one-vs-rest ROC curve of every class, one panel per model (test set)
    test_sensitivity_per_class     sensitivity of each class on the test set

The pipeline is the same as in AC_project.ipynb: 70/15/15 stratified split, preprocessing, feature
selection / reduction and normalization, all fitted only on the training part of each fold (no data leakage).

Feature set of each model (chosen in the notebook, section "Impact of feature selection and reduction"):
  KW   the 10 features selected with Kruskal-Wallis (redundant ones removed) - used by most models
  LDA  the 2 LDA components computed from all the features - used only where it improved the cross-validation
       F1 by clearly more than one standard deviation (> 0.015): kNN, Euclidean MDC and Decision Tree
The hyperparameters were tuned in the notebook with the cross-validation F1 score, for the feature set used;
if you tune a model again, update MODEL_SPECS below. The feature set is shown in the name of every model and in
models.csv.

To add a model, add one line to MODEL_SPECS. It only needs fit, predict and
predict_proba.

Usage:  python compare_models.py

Use of Generative AI: this script was written with the help of Claude (Anthropic), based on the code of
AC_project.ipynb, and reviewed by the authors.
"""

import os
import time

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import kruskal
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

# =============================================================================================
# Settings
# =============================================================================================

SEED = 42
N_SPLITS, N_REPEATS = 5, 3          # 15 cross-validation runs, as in the notebook
N_FEATURES = 10
CORR_THRESHOLD = 0.9

DATA_FILE = 'diabetes_risk.csv'
OUT_DIR = os.path.join('outputs', 'final_results')

TARGET = 'diabetes_risk'
ORDER = ['Low', 'Moderate', 'High']
METRICS = ['sensitivity', 'specificity', 'precision', 'f1', 'roc_auc']
METRIC_NAMES = {'sensitivity': 'Sensitivity', 'specificity': 'Specificity', 'precision': 'Precision',
                'f1': 'F1 score', 'roc_auc': 'ROC-AUC'}

# Colors: the 3 risk classes (same as the notebook) and the 3 data sets. Both palettes were checked for
# colorblind separation; every series also has a different marker and the numbers are in the tables.
CLASS_COLORS = {'Low': '#1f66c1', 'Moderate': '#d99100', 'High': '#b3202c'}
SPLIT_STYLE = {'Cross-validation': ('#257de0', 'o'), 'Validation': ('#f47230', 's'), 'Test': ('#00b894', 'D')}
NEUTRAL = '#44546a'

NUMERIC_COLS = ['age', 'bmi', 'hours_sleep_per_night', 'stress_level', 'fasting_blood_sugar', 'hba1c_level',
                'blood_pressure_systolic', 'blood_pressure_diastolic', 'waist_circumference_cm']
ORDINAL_COLS = ['physical_activity_level', 'alcohol_consumption', 'income_bracket']
ORDINAL_LEVELS = [['Sedentary', 'Moderate', 'Active'], ['Never', 'Occasional', 'Regular'], ['Low', 'Middle', 'High']]
BINARY_COLS = ['family_history_diabetes']
NOMINAL_COLS = ['gender', 'diet_type', 'smoking_status', 'city']
CONTINUOUS_COLS = NUMERIC_COLS + ORDINAL_COLS + BINARY_COLS
COLS_WITH_MISSING = ['smoking_status', 'alcohol_consumption', 'income_bracket']

plt.rcParams.update({
    'font.size': 10, 'axes.titlesize': 11, 'axes.labelsize': 10, 'legend.fontsize': 9,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.edgecolor': '#777777', 'axes.axisbelow': True, 'grid.color': '#E5E5E5',
    'figure.dpi': 110, 'savefig.dpi': 300,
})


# =============================================================================================
# Classifiers implemented in the notebook
# =============================================================================================

def softmax(scores):
    scores = scores - np.max(scores, axis=1, keepdims=True)
    e = np.exp(scores)
    return e / np.sum(e, axis=1, keepdims=True)


class EuclideanMDC(BaseEstimator, ClassifierMixin):
    """Euclidean Minimum Distance Classifier: nearest class centroid."""

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y)
        self.classes_ = np.unique(y)
        self.centroids_ = np.vstack([X[y == c].mean(axis=0) for c in self.classes_])
        return self

    def predict(self, X):
        return self.classes_[np.argmin(euclidean_distances(np.asarray(X), self.centroids_), axis=1)]

    def predict_proba(self, X):
        return softmax(-0.5 * euclidean_distances(np.asarray(X), self.centroids_) ** 2)


class MahalanobisMDC(BaseEstimator, ClassifierMixin):
    """Mahalanobis Minimum Distance Classifier (pooled=True: linear, pooled=False: quadratic)."""

    def __init__(self, pooled=True, regularization=1e-6):
        self.pooled = pooled
        self.regularization = regularization

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y)
        self.classes_ = np.unique(y)
        self.means_ = {c: X[y == c].mean(axis=0) for c in self.classes_}
        self.covs_ = {c: np.atleast_2d(np.cov(X[y == c].T)) for c in self.classes_}
        if self.pooled:
            pooled_cov = np.mean([self.covs_[c] for c in self.classes_], axis=0)
            self.covs_ = {c: pooled_cov for c in self.classes_}
        self.inv_covs_ = {c: np.linalg.pinv(self.covs_[c] + self.regularization * np.eye(X.shape[1]))
                          for c in self.classes_}
        return self

    def _distances(self, X):
        X = np.asarray(X)
        d = np.zeros((len(X), len(self.classes_)))
        for i, c in enumerate(self.classes_):
            diff = X - self.means_[c]
            d[:, i] = np.sqrt(np.maximum(np.sum((diff @ self.inv_covs_[c]) * diff, axis=1), 0))
        return d

    def predict(self, X):
        return self.classes_[np.argmin(self._distances(X), axis=1)]

    def predict_proba(self, X):
        return softmax(-0.5 * self._distances(X) ** 2)


class FisherLDAOneVsRest(BaseEstimator, ClassifierMixin):
    """Fisher LDA, one discriminant vector per class (one-vs-rest)."""

    def __init__(self, reg=1e-6):
        self.reg = reg

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y)
        self.classes_ = np.unique(y)
        weights, biases = [], []
        for c in self.classes_:
            X_pos, X_neg = X[y == c], X[y != c]
            m_pos, m_neg = X_pos.mean(axis=0), X_neg.mean(axis=0)
            Sw = (X_pos - m_pos).T @ (X_pos - m_pos) + (X_neg - m_neg).T @ (X_neg - m_neg)
            Sw += self.reg * np.eye(X.shape[1])
            w = np.linalg.pinv(Sw) @ (m_pos - m_neg)
            weights.append(w)
            biases.append(-0.5 * w @ (m_pos + m_neg))
        self.weights_, self.biases_ = np.array(weights), np.array(biases)
        return self

    def decision_function(self, X):
        return np.asarray(X) @ self.weights_.T + self.biases_

    def predict(self, X):
        return self.classes_[np.argmax(self.decision_function(X), axis=1)]

    def predict_proba(self, X):
        return softmax(self.decision_function(X))


class GaussianBayes(BaseEstimator, ClassifierMixin):
    """Bayes classifier with a multivariate Gaussian (full covariance) likelihood per class."""

    def __init__(self, pooled=False, priors='prevalence'):
        self.pooled = pooled
        self.priors = priors

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y)
        self.classes_, counts = np.unique(y, return_counts=True)
        self.priors_ = counts / len(y) if self.priors == 'prevalence' else np.full(len(counts), 1 / len(counts))
        self.means_ = {c: X[y == c].mean(axis=0) for c in self.classes_}
        self.covs_ = {c: np.atleast_2d(np.cov(X[y == c].T)) for c in self.classes_}
        if self.pooled:
            pooled_cov = np.mean([self.covs_[c] for c in self.classes_], axis=0)
            self.covs_ = {c: pooled_cov for c in self.classes_}
        return self

    def discriminant(self, X):
        X = np.asarray(X)
        g = np.zeros((len(X), len(self.classes_)))
        for i, c in enumerate(self.classes_):
            diff = X - self.means_[c]
            mahal_sq = np.sum(diff * np.linalg.solve(self.covs_[c], diff.T).T, axis=1)
            g[:, i] = (-0.5 * mahal_sq - 0.5 * X.shape[1] * np.log(2 * np.pi)
                       - 0.5 * np.linalg.slogdet(self.covs_[c])[1] + np.log(self.priors_[i]))
        return g

    def predict(self, X):
        return self.classes_[np.argmax(self.discriminant(X), axis=1)]

    def predict_proba(self, X):
        return softmax(self.discriminant(X))


class SVM(SVC):
    """SVC with a softmax of the decision function as class scores (needed for ROC-AUC)."""

    def predict_proba(self, X):
        return softmax(self.decision_function(X))


# =============================================================================================
# Models to compare (hyperparameters tuned in AC_project.ipynb with the cross-validation F1)
# =============================================================================================

FEATURE_SETS = {'kw': 'KW', 'lda': 'LDA'}
FEATURE_SET_NAMES = {'kw': '10 features selected with Kruskal-Wallis',
                     'lda': '2 LDA components (from all the features)'}

# name: (feature set, hyperparameters as text, function that creates the model)
MODEL_SPECS = {
    'Euclidean MDC':    ('lda', '-', lambda: EuclideanMDC()),
    'Mahalanobis MDC':  ('kw', 'pooled covariance', lambda: MahalanobisMDC(pooled=True)),
    'Fisher LDA':       ('kw', '-', lambda: FisherLDAOneVsRest()),
    'Bayes':            ('kw', 'covariance per class, priors = prevalence',
                         lambda: GaussianBayes(pooled=False, priors='prevalence')),
    'kNN':              ('lda', 'k = 151', lambda: KNeighborsClassifier(n_neighbors=151)),
    'Linear SVM':       ('kw', 'C = 2^-8, balanced', lambda: SVM(kernel='linear', C=2.0 ** -8,
                                                                 class_weight='balanced', cache_size=1000)),
    'RBF SVM':          ('kw', 'C = 2^6, gamma = 2^-13, balanced',
                         lambda: SVM(kernel='rbf', C=2.0 ** 6, gamma=2.0 ** -13, class_weight='balanced',
                                     cache_size=1000)),
    'Decision Tree':    ('lda', 'gini, max_depth = 2',
                         lambda: DecisionTreeClassifier(criterion='gini', max_depth=2, random_state=SEED)),
    'Random Forest':    ('kw', '100 trees, max_depth = 8, max_features = 5',
                         lambda: RandomForestClassifier(n_estimators=100, max_depth=8, max_features=5,
                                                        random_state=SEED, n_jobs=-1)),
    'AdaBoost':         ('kw', '200 learners of depth 3, learning rate = 0.1',
                         lambda: AdaBoostClassifier(DecisionTreeClassifier(max_depth=3), n_estimators=200,
                                                    learning_rate=0.1, random_state=SEED)),
}

# The name shown in the figures and tables includes the feature set, e.g. 'kNN (LDA)'
MODELS = {f'{name} ({FEATURE_SETS[fs]})': (fs, make_model) for name, (fs, _, make_model) in MODEL_SPECS.items()}


# =============================================================================================
# Pipeline (same as the notebook)
# =============================================================================================

def make_preprocessor():
    return ColumnTransformer([
        ('num', StandardScaler(), NUMERIC_COLS),
        ('ord', Pipeline([('imp', SimpleImputer(strategy='most_frequent')),
                          ('enc', OrdinalEncoder(categories=ORDINAL_LEVELS)),
                          ('sc', StandardScaler())]), ORDINAL_COLS),
        ('bin', OrdinalEncoder(categories=[['No', 'Yes']]), BINARY_COLS),
        ('nom', Pipeline([('imp', SimpleImputer(strategy='most_frequent')),
                          ('enc', OneHotEncoder(handle_unknown='ignore', sparse_output=False))]), NOMINAL_COLS),
    ], verbose_feature_names_out=False).set_output(transform='pandas')


def kruskal_scores(X, y):
    H = {col: kruskal(*[X.loc[y == c, col] for c in ORDER])[0] for col in X.columns}
    return pd.DataFrame({'H': pd.Series(H)}).sort_values('H', ascending=False)


def uncorrelated_features(X, scores):
    corr = X[CONTINUOUS_COLS].corr(method='spearman').abs()
    drop = set()
    for i, a in enumerate(CONTINUOUS_COLS):
        for b in CONTINUOUS_COLS[i + 1:]:
            if corr.loc[a, b] > CORR_THRESHOLD and a not in drop and b not in drop:
                drop.add(a if scores.loc[a, 'H'] < scores.loc[b, 'H'] else b)
    return [c for c in X.columns if c not in drop]


def select_features(X, y):
    scores = kruskal_scores(X, y)
    kept = uncorrelated_features(X, scores)
    return list(scores.loc[kept].nlargest(N_FEATURES, 'H').index)


def prepare(X_fit, y_fit, *others, feature_set='kw'):
    """
    Fit preprocessing, feature selection / reduction and normalization on X_fit and apply them to every set.
    'kw'  -> the 10 features selected with Kruskal-Wallis
    'lda' -> LDA on all the features (2 components)
    """
    prep = make_preprocessor().fit(X_fit)
    Xp_fit = prep.transform(X_fit)
    if feature_set == 'kw':
        cols = select_features(Xp_fit, y_fit)
    else:
        # one one-hot column per nominal feature is redundant (they sum to 1), so it is dropped
        redundant = [next(c for c in Xp_fit.columns if c.startswith(f + '_')) for f in NOMINAL_COLS]
        cols = [c for c in Xp_fit.columns if c not in redundant]
    norm = StandardScaler().fit(Xp_fit[cols])
    sets = [norm.transform(Xp_fit[cols])] + [norm.transform(prep.transform(X)[cols]) for X in others]
    if feature_set == 'lda':
        lda = LinearDiscriminantAnalysis(n_components=2).fit(sets[0], y_fit)
        sets = [lda.transform(X) for X in sets]
    return sets


def compute_metrics(y_true, y_pred, y_proba, classes):
    """Metrics averaged over the 3 classes (each class against the other two)."""
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    tp = np.diag(cm)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    tn = cm.sum() - tp - fp - fn
    return {
        'sensitivity': recall_score(y_true, y_pred, average='macro'),
        'specificity': np.mean(tn / (tn + fp)),
        'precision': precision_score(y_true, y_pred, average='macro', zero_division=0),
        'f1': f1_score(y_true, y_pred, average='macro'),
        'roc_auc': roc_auc_score(y_true, y_proba, multi_class='ovr', labels=classes),
    }


def load_data():
    data = pd.read_csv(DATA_FILE).drop(columns=['patient_id'])
    X, y = data.drop(columns=[TARGET]), data[TARGET]
    X_train, X_rest, y_train, y_rest = train_test_split(X, y, test_size=0.30, stratify=y, random_state=SEED)
    X_val, X_test, y_val, y_test = train_test_split(X_rest, y_rest, test_size=0.50, stratify=y_rest,
                                                    random_state=SEED)
    return X_train, y_train, X_val, y_val, X_test, y_test


def make_cv_folds(X_train, y_train, feature_set):
    """The 15 folds of one feature set, already prepared (computed once and reused by every model)."""
    folds = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED)
    prepared = []
    for tr, te in folds.split(X_train, y_train):
        X_tr, X_te = prepare(X_train.iloc[tr], y_train.iloc[tr], X_train.iloc[te], feature_set=feature_set)
        prepared.append((X_tr, y_train.iloc[tr], X_te, y_train.iloc[te]))
    return prepared


# =============================================================================================
# Experiments
# =============================================================================================

def run_cross_validation(cv_folds):
    rows = []
    for name, (feature_set, make_model) in MODELS.items():
        start = time.time()
        for run, (X_tr, y_tr, X_te, y_te) in enumerate(cv_folds[feature_set], start=1):
            model = make_model().fit(X_tr, y_tr)
            scores = compute_metrics(y_te, model.predict(X_te), model.predict_proba(X_te), model.classes_)
            rows.append({'model': name, 'run': run, **scores})
        print(f'  {name:<20} {time.time() - start:6.1f} s')
    return pd.DataFrame(rows)


def run_holdout(prepared, y_train, y_sets):
    """Train on the whole training set and evaluate on the validation and test sets."""
    rows, predictions = [], {}
    for name, (feature_set, make_model) in MODELS.items():
        X_train_fs, X_val_fs, X_test_fs = prepared[feature_set]
        model = make_model().fit(X_train_fs, y_train)
        sets = {'Validation': (X_val_fs, y_sets['Validation']), 'Test': (X_test_fs, y_sets['Test'])}
        for split, (X, y) in sets.items():
            pred, proba = model.predict(X), model.predict_proba(X)
            rows.append({'model': name, 'set': split, **compute_metrics(y, pred, proba, model.classes_)})
            predictions[name, split] = (pred, proba, model.classes_)
    return pd.DataFrame(rows), predictions


def summarize_cv(cv_runs):
    g = cv_runs.groupby('model', sort=False)[METRICS]
    q1, q3 = g.quantile(0.25), g.quantile(0.75)
    summary = pd.concat({'mean': g.mean(), 'std': g.std(), 'median': g.median(), 'iqr': q3 - q1}, axis=1)
    summary = summary.swaplevel(axis=1)[[(m, s) for m in METRICS for s in ('mean', 'std', 'median', 'iqr')]]
    return summary.sort_values(('f1', 'mean'), ascending=False)


# =============================================================================================
# Tables
# =============================================================================================

def save_tables(cv_runs, summary, holdout, sens_per_class):
    pd.DataFrame([{'model': f'{name} ({FEATURE_SETS[fs]})', 'feature_set': FEATURE_SET_NAMES[fs],
                   'hyperparameters': params} for name, (fs, params, _) in MODEL_SPECS.items()]
                 ).to_csv(os.path.join(OUT_DIR, 'models.csv'), index=False)
    cv_runs.to_csv(os.path.join(OUT_DIR, 'cv_runs.csv'), index=False)

    flat = summary.copy()
    flat.columns = [f'{m}_{s}' for m, s in flat.columns]
    flat.round(4).to_csv(os.path.join(OUT_DIR, 'cv_summary.csv'))
    holdout.round(4).to_csv(os.path.join(OUT_DIR, 'holdout_metrics.csv'), index=False)
    sens_per_class.round(4).to_csv(os.path.join(OUT_DIR, 'sensitivity_per_class.csv'))


# =============================================================================================
# Figures
# =============================================================================================

def save_fig(fig, name):
    fig.savefig(os.path.join(OUT_DIR, f'{name}.png'), bbox_inches='tight')
    plt.close(fig)


def plot_cv_boxplots(cv_runs, model_order):
    """One panel per metric: distribution over the 15 runs (box = IQR, line = median, dot = mean)."""
    fig, axes = plt.subplots(1, len(METRICS), figsize=(3.2 * len(METRICS), 0.45 * len(model_order) + 1.6),
                             sharey=True)
    for ax, metric in zip(axes, METRICS):
        data = [cv_runs.loc[cv_runs['model'] == m, metric] for m in model_order]
        ax.boxplot(data, orientation='horizontal', widths=0.55, patch_artist=True,
                   boxprops=dict(facecolor='#dfe5ee', edgecolor=NEUTRAL),
                   medianprops=dict(color=NEUTRAL, linewidth=2), whiskerprops=dict(color=NEUTRAL),
                   capprops=dict(color=NEUTRAL), flierprops=dict(marker='o', markersize=3, markeredgecolor=NEUTRAL))
        ax.scatter([d.mean() for d in data], range(1, len(data) + 1), color='white', edgecolor=NEUTRAL,
                   s=22, zorder=3)
        ax.set_title(METRIC_NAMES[metric])
        ax.grid(True, axis='x')
    axes[0].set_yticks(range(1, len(model_order) + 1), model_order)
    axes[0].invert_yaxis()
    fig.suptitle(f'Cross-validation: distribution over {N_SPLITS * N_REPEATS} runs '
                 f'(box = IQR, line = median, white dot = mean)', y=1.02)
    fig.tight_layout()
    save_fig(fig, 'cv_boxplots')


def plot_cv_heatmap(summary):
    means = summary.xs('mean', axis=1, level=1)[METRICS]
    stds = summary.xs('std', axis=1, level=1)[METRICS]
    labels = means.map(lambda v: f'{v:.3f}') + '\n± ' + stds.map(lambda v: f'{v:.3f}')
    fig, ax = plt.subplots(figsize=(8, 0.6 * len(means) + 1.5))
    sns.heatmap(means, annot=labels, fmt='', cmap='Blues', linewidths=0.5, ax=ax, annot_kws={'size': 8},
                xticklabels=[METRIC_NAMES[m] for m in METRICS],
                cbar_kws={'label': 'Mean over the cross-validation runs'})
    ax.set_ylabel('')
    ax.set_title(f'Cross-validation: mean ± std of each metric ({N_SPLITS * N_REPEATS} runs)')
    ax.tick_params(axis='y', rotation=0)
    fig.tight_layout()
    save_fig(fig, 'cv_summary_heatmap')


def plot_f1_by_set(summary, holdout, model_order):
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(model_order) + 1.5))
    y = np.arange(len(model_order))
    offsets = {'Cross-validation': -0.2, 'Validation': 0.0, 'Test': 0.2}
    for split, (color, marker) in SPLIT_STYLE.items():
        if split == 'Cross-validation':
            mean = summary.loc[model_order, ('f1', 'mean')].values
            std = summary.loc[model_order, ('f1', 'std')].values
            ax.errorbar(mean, y + offsets[split], xerr=std, fmt=marker, color=color, capsize=3,
                        markersize=7, label='Cross-validation (mean ± std)')
        else:
            values = holdout[holdout['set'] == split].set_index('model').loc[model_order, 'f1'].values
            ax.scatter(values, y + offsets[split], marker=marker, color=color, s=45, label=split, zorder=3)
    ax.set_yticks(y, model_order)
    ax.invert_yaxis()
    ax.set_xlabel('F1 score (macro)')
    ax.set_title('F1 score in cross-validation, validation and test')
    ax.grid(True, axis='x')
    handles, names = ax.get_legend_handles_labels()
    first = names.index('Cross-validation (mean ± std)')          # cross-validation first, as in the title
    handles, names = [handles[first]] + handles[:first] + handles[first + 1:], [names[first]] + names[:first] + names[first + 1:]
    ax.legend(handles, names, loc='upper center', bbox_to_anchor=(0.5, -0.12), ncol=3, frameon=False)
    fig.tight_layout()
    save_fig(fig, 'f1_cv_validation_test')


def grid_shape(n, max_cols=4):
    cols = min(n, max_cols)
    return int(np.ceil(n / cols)), cols


def plot_confusion_matrices(y_test, predictions, model_order):
    rows, cols = grid_shape(len(model_order))
    fig, axes = plt.subplots(rows, cols, figsize=(3.4 * cols, 3.2 * rows), squeeze=False)
    for ax, name in zip(axes.flat, model_order):
        cm = confusion_matrix(y_test, predictions[name, 'Test'][0], labels=ORDER)
        percent = cm / cm.sum(axis=1, keepdims=True)
        labels = [[f'{n}\n({p:.0%})' for n, p in zip(rn, rp)] for rn, rp in zip(cm, percent)]
        sns.heatmap(percent, annot=labels, fmt='', cmap='Blues', vmin=0, vmax=1, linewidths=0.5, cbar=False,
                    ax=ax, xticklabels=ORDER, yticklabels=ORDER, annot_kws={'size': 8})
        ax.set_title(name)
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Actual')
        ax.tick_params(axis='y', rotation=0)
    for ax in axes.flat[len(model_order):]:
        ax.axis('off')
    fig.suptitle('Confusion matrices on the test set (% of the actual class)', y=1.01)
    fig.tight_layout()
    save_fig(fig, 'test_confusion_matrices')


def plot_roc_curves(y_test, predictions, model_order):
    rows, cols = grid_shape(len(model_order))
    fig, axes = plt.subplots(rows, cols, figsize=(3.4 * cols, 3.3 * rows), squeeze=False, sharex=True, sharey=True)
    for ax, name in zip(axes.flat, model_order):
        _, proba, classes = predictions[name, 'Test']
        for c in ORDER:
            fpr, tpr, _ = roc_curve(y_test == c, proba[:, list(classes).index(c)])
            auc = roc_auc_score(y_test == c, proba[:, list(classes).index(c)])
            ax.plot(fpr, tpr, color=CLASS_COLORS[c], linewidth=2, label=f'{c} ({auc:.3f})')
        ax.plot([0, 1], [0, 1], color='#999999', linestyle='--', linewidth=1)
        ax.set_title(name)
        ax.legend(title='Class (AUC)', loc='lower right', fontsize=7, title_fontsize=7)
        ax.grid(True)
    for ax in axes[-1]:
        ax.set_xlabel('1 - Specificity')
    for ax in axes[:, 0]:
        ax.set_ylabel('Sensitivity')
    for ax in axes.flat[len(model_order):]:
        ax.axis('off')
    fig.suptitle('ROC curves on the test set (each class against the other two)', y=1.01)
    fig.tight_layout()
    save_fig(fig, 'test_roc_curves')


def plot_sensitivity_per_class(sens_per_class, model_order):
    fig, ax = plt.subplots(figsize=(8, 0.6 * len(model_order) + 1.5))
    y = np.arange(len(model_order))
    height = 0.26
    for i, c in enumerate(ORDER):
        values = sens_per_class.loc[model_order, c].values
        pos = y + (i - 1) * height
        ax.barh(pos, values, height=height - 0.03, color=CLASS_COLORS[c], label=c)
        for p, v in zip(pos, values):
            ax.text(v + 0.005, p, f'{v:.2f}', va='center', fontsize=7, color='#333333')
    ax.set_yticks(y, model_order)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.05)
    ax.set_xlabel('Sensitivity (test set)')
    ax.set_title('Sensitivity of each risk class on the test set')
    ax.grid(True, axis='x')
    ax.legend(title='Diabetes risk', loc='upper center', bbox_to_anchor=(0.5, -0.1), ncol=3, frameon=False)
    fig.tight_layout()
    save_fig(fig, 'test_sensitivity_per_class')


# =============================================================================================
# Main
# =============================================================================================

def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    X_train, y_train, X_val, y_val, X_test, y_test = load_data()
    print(f'Train {len(X_train)} | Validation {len(X_val)} | Test {len(X_test)}')

    print(f'Preparing the {N_SPLITS * N_REPEATS} cross-validation folds for each feature set...')
    cv_folds = {fs: make_cv_folds(X_train, y_train, fs) for fs in FEATURE_SETS}

    print('Cross-validation:')
    cv_runs = run_cross_validation(cv_folds)
    summary = summarize_cv(cv_runs)
    model_order = list(summary.index)          # sorted by mean CV F1 in every figure

    print('Training on the whole training set and evaluating on validation and test...')
    prepared = {fs: prepare(X_train, y_train, X_val, X_test, feature_set=fs) for fs in FEATURE_SETS}
    holdout, predictions = run_holdout(prepared, y_train, {'Validation': y_val, 'Test': y_test})

    sens_per_class = pd.DataFrame({name: recall_score(y_test, predictions[name, 'Test'][0], labels=ORDER,
                                                      average=None) for name in model_order}, index=ORDER).T

    save_tables(cv_runs, summary, holdout, sens_per_class)
    plot_cv_boxplots(cv_runs, model_order)
    plot_cv_heatmap(summary)
    plot_f1_by_set(summary, holdout, model_order)
    plot_confusion_matrices(y_test, predictions, model_order)
    plot_roc_curves(y_test, predictions, model_order)
    plot_sensitivity_per_class(sens_per_class, model_order)

    print()
    print('Cross-validation (mean F1, sorted):')
    print(summary[('f1', 'mean')].round(3).to_string())
    print()
    print('Test set:')
    print(holdout[holdout['set'] == 'Test'].set_index('model').loc[model_order, METRICS].round(3).to_string())
    print()
    print(f'Results saved in {os.path.abspath(OUT_DIR)}')


if __name__ == '__main__':
    main()
