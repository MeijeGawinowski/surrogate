from pathlib import Path
import pandas as pd
import pytest
from openalea.surrogate.preprocessing import normalize

DATA = Path(__file__).parent / "data"

@pytest.fixture(scope="session")
def bounds():
    b = pd.read_csv(DATA / "bounds_rapeseed.csv")
    return b[["Minimum", "Maximum"]].reset_index(drop=True)

@pytest.fixture(scope="session")
def data(bounds):
    X = pd.read_csv(DATA / "DOE_MM_rapeseed.csv", index_col=0)
    Y = pd.read_csv(DATA / "Y_monocrop_rapeseed.csv", index_col=0)
    Xn = pd.DataFrame(normalize(X, bounds), columns=X.columns)
    n = int(0.75 * len(X))
    return Xn.iloc[:n], Y.iloc[:n], Xn.iloc[n:], Y.iloc[n:]
