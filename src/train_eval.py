
import os
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import roc_auc_score
from sklearn.inspection import permutation_importance
from .data import make_panel

def rolling_train_backtest(df, window=24, horizon=3):
    df = df.sort_values(['t','acc'])
    features = ['fico','util','dti','unemp','gdp','cpi']
    metrics = []
    for split in range(window, df['t'].max()-horizon):
        tr = df[df['t']<split]
        te = df[(df['t']>=split) & (df['t']<split+horizon)]
        Xtr,ytr = tr[features], tr['default']
        Xte,yte = te[features], te['default']
        gb = GradientBoostingClassifier(random_state=0)
        cal = CalibratedClassifierCV(gb, method='isotonic', cv=3)
        cal.fit(Xtr,ytr)
        proba = cal.predict_proba(Xte)[:,1]
        auc = roc_auc_score(yte, proba)
        metrics.append({'split_t':int(split),'AUC':float(auc),'N':int(len(yte))})
    return pd.DataFrame(metrics)

def importance_plot(df):
    os.makedirs('out', exist_ok=True)
    features = ['fico','util','dti','unemp','gdp','cpi']
    X = df[features]; y = df['default']
    gb = GradientBoostingClassifier(random_state=0)
    gb.fit(X,y)
    imp = permutation_importance(gb, X, y, n_repeats=3, random_state=0).importances_mean
    import numpy as np
    import matplotlib.pyplot as plt
    plt.figure()
    order = np.argsort(imp)[::-1]
    plt.bar(np.array(features)[order], imp[order])
    plt.title('Permutation Importance')
    plt.tight_layout()
    plt.savefig('out/importance.png', bbox_inches='tight')

def main():
    os.makedirs('out', exist_ok=True)
    df = make_panel()
    met = rolling_train_backtest(df, window=24, horizon=3)
    met.to_csv('out/backtest.csv', index=False)
    importance_plot(df)
    print(met.tail())

if __name__ == '__main__':
    main()
