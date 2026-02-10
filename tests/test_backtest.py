
from src.data import make_panel
from src.train_eval import rolling_train_backtest

def test_backtest_runs():
    df = make_panel(n_accounts=500, periods=24)
    met = rolling_train_backtest(df, window=12, horizon=3)
    assert len(met) > 0
    assert {'split_t','AUC'} <= set(met.columns)
