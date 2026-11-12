import pandas as pd

from src.monitoring import population_stability_index


def test_psi_is_zero_for_identical_distributions():
    values = pd.Series([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    assert population_stability_index(values, values) == 0.0
