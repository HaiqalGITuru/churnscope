import numpy as np

from src.explain import _bundle, explain, predict
from src.features import load


def test_contributions_add_up_to_the_prediction():
    _, _, coef, intercept, _, mean_x = _bundle()
    row = load().iloc[[10]]
    logit_avg = intercept + coef @ mean_x
    total = logit_avg + explain(row)["contribution"].sum()
    assert np.isclose(1 / (1 + np.exp(-total)), predict(row)[0], atol=1e-6)
