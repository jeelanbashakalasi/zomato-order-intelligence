"""Read-only reproduction checks for the frozen Stage 1 ETA model.

Run from the repository root: python -m tests.partB_eta_reproduction_checks
Only load the project's own trusted model. No fitting or experiment logging.
"""
import csv
import hashlib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from src.features import build_features
from src.eta_residuals import analyze_eta_residuals

MODEL = Path('models/eta_pipeline.joblib')
LOG = Path('experiments/experiment_log.csv')
TRAIN = Path('data/train.csv')
TEST = Path('data/test.csv')
RESTAURANTS = Path('data/restaurants.csv')
TARGET = 'delivery_time_min'
EXPECTED_MODEL_HASH = 'c90620421f76cbd8d0375f69e11d93db8b304fc04edf0931b94a1b16e8d995d7'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    print('=== Stage 1 Cache-Independent Reproduction ===')
    paths = [MODEL, LOG, TRAIN, TEST, RESTAURANTS,
             Path('reports/partB_eta_model.md')]
    before = {p: digest(p) for p in paths}
    assert MODEL.stat().st_size == 3414
    assert before[MODEL] == EXPECTED_MODEL_HASH
    print('1. Trusted project artifact size and checksum: PASS')

    with LOG.open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len({r['run_id'] for r in rows}) == 66
    final_rows = [r for r in rows if r['run_id'] == 'FINAL']
    assert len(final_rows) == 1
    final = final_rows[0]
    assert final['model'] == 'Lasso'
    assert all(r['data_version'] == before[TRAIN] for r in rows)
    assert all(not r[k] for r in rows if r['run_id'] != 'FINAL'
               for k in ('test_rmse', 'test_mae', 'test_r2'))
    train = pd.read_csv(TRAIN)
    test = pd.read_csv(TEST)
    assert len(train) == 9568 and len(test) == 2392
    assert train.order_id.is_unique and test.order_id.is_unique
    assert set(train.order_id).isdisjoint(test.order_id)
    print('2. Dataset and FINAL log integrity: PASS')

    # Only deserialize the verified, locally created, trusted project model.
    pipeline = joblib.load(MODEL)
    assert isinstance(pipeline, Pipeline)
    assert list(pipeline.named_steps) == ['features', 'preprocessor', 'model']
    assert pipeline.named_steps['features'].func is build_features
    model = pipeline.named_steps['model']
    assert isinstance(model, Lasso) and model.alpha == 0.01
    check_is_fitted(model)
    print('3. Saved fitted pipeline reload: PASS')

    X = test.drop(columns=[TARGET])
    y = test[TARGET].to_numpy(dtype=float)
    five = pipeline.predict(X.iloc[:5])
    np.testing.assert_array_equal(test.order_id.iloc[:5].to_numpy(),
                                  [100376, 105045, 105272, 104708, 101619])
    np.testing.assert_allclose(five, [50.158452527, 59.072642827,
                                      57.556577697, 37.420849794,
                                      58.148111274], rtol=0, atol=1e-6)
    print('4. Five documented test predictions: PASS')

    # Reproduce existing metrics with the frozen artifact, not a new model.
    pred = pipeline.predict(X)
    assert len(pred) == 2392 and np.isfinite(pred).all()
    rmse = root_mean_squared_error(y, pred)
    mae = mean_absolute_error(y, pred)
    r2 = r2_score(y, pred)
    np.testing.assert_allclose([rmse, mae, r2],
        [float(final[k]) for k in ('test_rmse', 'test_mae', 'test_r2')],
        rtol=0, atol=1e-8)
    baseline = root_mean_squared_error(y, np.full(len(y), train[TARGET].mean()))
    improvement = 100 * (1 - rmse / baseline)
    np.testing.assert_allclose([baseline, improvement], [14.749624, 62.155055],
                               rtol=0, atol=1e-6)
    assert improvement >= 30
    print('5. Existing FINAL metrics and baseline target reproduced: PASS')

    frame = test[['order_id', 'city', 'distance_km']].copy()
    frame['actual'] = y
    frame['predicted'] = pred
    result = analyze_eta_residuals(frame)
    overall = result['overall']
    np.testing.assert_allclose([overall['residual_mean'], overall['residual_std']],
                               [0.008571, 5.581981], rtol=0, atol=1e-6)
    cities = result['city_table'].set_index('city')
    distances = result['distance_table'].set_index('distance_segment')
    for name, count, rmse_expected, sd_expected in [
        ('Bengaluru', 518, 5.283288, 5.283283),
        ('Delhi', 450, 5.479532, 5.476818),
        ('Hyderabad', 426, 5.438269, 5.437901),
        ('Mumbai', 525, 5.427323, 5.423838),
        ('Pune', 473, 6.253588, 6.247010),
    ]:
        row = cities.loc[name]
        assert row['orders'] == count
        np.testing.assert_allclose([row['rmse'], row['residual_std']],
                                    [rmse_expected, sd_expected], rtol=0, atol=1e-6)
    for name, count, rmse_expected, sd_expected in [
        ('short', 950, 4.349784, 4.348125),
        ('medium', 1021, 4.964354, 4.954955),
        ('long', 330, 6.313468, 6.308044),
        ('distance missing', 91, 14.157909, 14.083601),
    ]:
        row = distances.loc[name]
        assert row['orders'] == count
        np.testing.assert_allclose([row['rmse'], row['residual_std']],
                                    [rmse_expected, sd_expected], rtol=0, atol=1e-6)
    assert result['missing_distance_count'] == 91
    print('6. Existing B7 residual and segment results reproduced: PASS')

    assert all(digest(p) == h for p, h in before.items())
    print('7. Model, report, datasets and experiment log unchanged: PASS')
    print(f'\nBaseline RMSE: {baseline:.6f}')
    print(f'FINAL RMSE: {rmse:.6f}')
    print(f'FINAL MAE: {mae:.6f}')
    print(f'FINAL R2: {r2:.6f}')
    print(f'RMSE improvement: {improvement:.6f}%')
    print('Missing-distance orders:', result['missing_distance_count'])
    print('Test dataset SHA-256:', before[TEST])
    print('\nAll 7 cache-independent reproduction checks passed.')
    print('No external evaluation cache used.')
    print('No model training, tuning or experiment logging performed.')


if __name__ == '__main__':
    main()
