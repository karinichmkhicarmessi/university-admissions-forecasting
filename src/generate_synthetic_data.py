"""Create entirely fictional daily application counts; no private data is read."""
from pathlib import Path
import numpy as np
import pandas as pd

DAYS = 84
SEED = 271828

def generate(seed=SEED, first_year=2015, last_year=2024):
    rng = np.random.default_rng(seed)
    rows = []
    for year in range(first_year, last_year + 1):
        start = pd.Timestamp(year=year, month=6, day=1)
        for day in range(DAYS):
            date = start + pd.Timedelta(days=day)
            # Invented seasonal intensity; all coefficients selected for this demo.
            wave = 0.70 + 0.36 * np.exp(-((day - 30) / 17) ** 2) + 0.25 * np.exp(-((day - 62) / 11) ** 2)
            weekday = 0.80 if date.weekday() >= 5 else 1.0
            trend = 1.0 + 0.025 * (year - first_year)
            synthetic_interruption = 0.76 if year == 2020 else (0.90 if year == 2021 else 1.0)
            mu = max(2.0, 95.0 * wave * weekday * trend * synthetic_interruption)
            shape = 12.0  # overdispersion in fictional observations
            latent_rate = rng.gamma(shape, mu / shape)
            count = int(rng.poisson(latent_rate))
            rows.append((date.date().isoformat(), year, day, count))
    return pd.DataFrame(rows, columns=['date', 'year', 'day_of_season', 'applications'])

if __name__ == '__main__':
    output = Path(__file__).resolve().parents[1] / 'data' / 'synthetic_applications.csv'
    output.parent.mkdir(exist_ok=True, parents=True)
    generate().to_csv(output, index=False)
    print(f'Wrote {output}')
