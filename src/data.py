
import numpy as np, pandas as pd

def make_panel(n_accounts=2000, periods=36, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(periods)
    unemp = 4 + 2*np.sin(t/6) + rng.normal(0,0.3, periods)
    gdp = 2 + 0.5*np.cos(t/5) + rng.normal(0,0.2, periods)
    cpi = 2 + 0.3*np.sin(t/7) + rng.normal(0,0.1, periods)
    rows = []
    for acc in range(n_accounts):
        fico = rng.normal(700, 60)
        util = rng.beta(2,4)*0.9
        dti = rng.beta(2,5)*0.9
        base = -6 + 0.002*(750-fico) + 1.2*util + 1.5*dti
        for tt in range(periods):
            z = base + 0.2*(unemp[tt]-4) - 0.1*(gdp[tt]-2) + 0.05*(cpi[tt]-2)
            p = 1/(1+np.exp(-z))
            y = rng.binomial(1, p)
            rows.append({'t':tt,'acc':acc,'fico':fico,'util':util,'dti':dti,'unemp':unemp[tt],'gdp':gdp[tt],'cpi':cpi[tt],'default':y})
    return pd.DataFrame(rows)
