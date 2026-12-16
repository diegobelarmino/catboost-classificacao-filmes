from pathlib import Path

import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from filmes.dados import carregar, combinacao_rotulos

RAIZ = Path(__file__).resolve().parents[1]
CSV = RAIZ / "data" / "raw" / "movies.csv"


@pytest.fixture(scope="session")
def base() -> pd.DataFrame:
    return carregar(CSV)


@pytest.fixture(scope="session")
def base_pequena(base: pd.DataFrame) -> pd.DataFrame:
    amostra, _ = train_test_split(
        base,
        train_size=400,
        random_state=7,
        stratify=combinacao_rotulos(base),
    )
    return amostra.sort_index().reset_index(drop=True)
