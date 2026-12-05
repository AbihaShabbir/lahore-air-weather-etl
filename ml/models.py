"""STEP 3: the models we compare, and the settings we search over.

Every model is wrapped in the same Pipeline (features.build_pipeline), so the comparison
is fair: same preprocessing, same split, same scoring.
"""
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from . import ml_config as mc

# search = None -> no tuning, "grid" -> GridSearchCV, "random" -> RandomizedSearchCV
# "balanced" class weights make mistakes on rare classes cost more, so the model does
# not just learn to guess the common class.


def candidates():
    return [
        {"name": "Baseline (most frequent class)",
         "estimator": DummyClassifier(strategy="most_frequent"),
         "search": None, "params": {}},

        {"name": "Logistic regression",
         "estimator": LogisticRegression(max_iter=3000, class_weight="balanced"),
         "search": "grid",
         "params": {"model__C": [0.01, 0.1, 1, 10, 100]}},

        {"name": "Random forest",
         "estimator": RandomForestClassifier(n_estimators=200, class_weight="balanced_subsample",
                                             random_state=mc.RANDOM_STATE, n_jobs=-1),
         "search": "grid",
         "params": {"model__max_depth": [6, 10, 14],
                    "model__min_samples_leaf": [10, 30]}},

        {"name": "Gradient boosting",
         "estimator": HistGradientBoostingClassifier(max_iter=200, class_weight="balanced",
                                                     random_state=mc.RANDOM_STATE),
         "search": "random",
         "params": {"model__learning_rate": [0.03, 0.05, 0.1],
                    "model__max_depth": [3, 5, 8],
                    "model__max_leaf_nodes": [15, 31],
                    "model__min_samples_leaf": [20, 50, 100],
                    "model__l2_regularization": [0.0, 1.0, 10.0]}},
    ]
