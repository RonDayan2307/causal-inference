"""
Generate all graph assets used in the Danceability → Popularity presentation.

Input:  dataset_merged.csv
Output: PNG files in ./presentation_graphs_output/

Notes:
- The simple-regression line is estimated directly from the data.
- The log graph uses ln(popularity + 1), because ln(0) is undefined.
- The coefficient comparison chart is computed from scratch from the data for
  all three specifications (no hardcoded values):
    Simple                          -> popularity ~ danceability
    Audio controls                  -> + audio features + explicit
    Full model with genre fixed FE  -> + genre dummies, where a song tagged with
                                       several genres counts once per genre
                                       (rows exploded on ';').
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

DATA_PATH = Path("dataset_merged.csv")
OUT_DIR = Path("presentation_graphs_output")
OUT_DIR.mkdir(exist_ok=True)

# Audio-feature controls (danceability and explicit are handled separately).
AUDIO_CONTROLS = [
    "energy",
    "tempo",
    "loudness",
    "valence",
    "acousticness",
    "instrumentalness",
    "liveness",
    "speechiness",
    "duration_ms",
]


def fit_simple_ols(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """Return intercept, slope, and R^2 for y = intercept + slope*x."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    X = np.column_stack([np.ones(len(x)), x])
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    y_hat = X @ beta
    ss_res = np.sum((y - y_hat) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot
    return float(beta[0]), float(beta[1]), float(r2)


def plot_simple_scatter(df: pd.DataFrame) -> None:
    data = df[["danceability", "popularity"]].dropna().copy()
    intercept, slope, r2 = fit_simple_ols(data["danceability"], data["popularity"])

    x_line = np.linspace(0, 1, 200)
    y_line = intercept + slope * x_line

    plt.figure(figsize=(10, 6))
    plt.scatter(data["danceability"], data["popularity"], s=8, alpha=0.15)
    plt.plot(x_line, y_line, linewidth=2)
    plt.title(f"Simple regression: Popularity = {intercept:.2f} + {slope:.2f} × Danceability")
    plt.xlabel("Danceability (0–1)")
    plt.ylabel("Popularity (0–100)")
    plt.xlim(0, 1)
    plt.ylim(0, 100)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "scatter_simple_regression.png", dpi=200)
    plt.close()


def plot_log_scatter(df: pd.DataFrame) -> None:
    data = df[["danceability", "popularity"]].dropna().copy()
    data["log_popularity_plus1"] = np.log(data["popularity"] + 1)
    intercept, slope, _ = fit_simple_ols(data["danceability"], data["log_popularity_plus1"])

    x_line = np.linspace(0, 1, 200)
    y_line = intercept + slope * x_line

    plt.figure(figsize=(10, 6))
    plt.scatter(data["danceability"], data["log_popularity_plus1"], s=8, alpha=0.15)
    plt.plot(x_line, y_line, linewidth=2)
    plt.title("Log-transformed Popularity vs. Danceability")
    plt.xlabel("Danceability")
    plt.ylabel("ln(Popularity + 1)")
    plt.xlim(0, 1)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "scatter_log_popularity_vs_danceability.png", dpi=200)
    plt.close()


def _explicit_to_numeric(series: pd.Series) -> pd.Series:
    return series.astype(str).str.lower().map({"true": 1.0, "false": 0.0})


def _ols_danceability_coef(design: pd.DataFrame, y: np.ndarray) -> float:
    """OLS of y on an intercept plus `design`; return the coefficient on the
    first design column, which is always 'danceability' here."""
    X = np.column_stack([np.ones(len(design)), design.to_numpy(dtype=float)])
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    return float(beta[1])


def compute_model_coefficients(df: pd.DataFrame) -> list[float]:
    """Estimate the Danceability coefficient from scratch under three specs.

    1. Simple:        popularity ~ danceability
    2. Audio controls: + audio features + explicit
    3. Full + genre FE: + genre dummies, with each song counted once per genre
       (rows exploded on ';'); 114 genres in this dataset.
    """
    # 1) Simple regression.
    simple = df[["danceability", "popularity"]].dropna()
    _, simple_coef, _ = fit_simple_ols(simple["danceability"], simple["popularity"])

    # 2) Audio controls (danceability first so its coefficient is recoverable).
    base_cols = ["danceability"] + AUDIO_CONTROLS + ["explicit"]
    audio = df[base_cols + ["popularity"]].dropna().copy()
    audio["explicit"] = _explicit_to_numeric(audio["explicit"])
    audio = audio.dropna()
    audio_coef = _ols_danceability_coef(
        audio[["danceability"] + AUDIO_CONTROLS + ["explicit"]],
        audio["popularity"].to_numpy(dtype=float),
    )

    # 3) Full model with genre fixed effects: one row per (song, genre).
    exploded = df.copy()
    exploded["genre"] = exploded["track_genre"].astype(str).str.split(";")
    exploded = exploded.explode("genre")
    exploded["genre"] = exploded["genre"].str.strip()
    exploded = exploded[base_cols + ["popularity", "genre"]].copy()
    exploded["explicit"] = _explicit_to_numeric(exploded["explicit"])
    exploded = exploded[exploded["genre"] != ""].dropna()
    genre_dummies = pd.get_dummies(exploded["genre"], drop_first=True).astype(float)
    design = pd.concat(
        [
            exploded[["danceability"] + AUDIO_CONTROLS + ["explicit"]].reset_index(drop=True),
            genre_dummies.reset_index(drop=True),
        ],
        axis=1,
    )
    full_coef = _ols_danceability_coef(design, exploded["popularity"].to_numpy(dtype=float))

    return [simple_coef, audio_coef, full_coef]


def plot_coefficients(coefficients: list[float]) -> None:
    models = ["Simple regression", "Audio controls", "Full model\n+ genre FE"]

    plt.figure(figsize=(8, 5))
    bars = plt.bar(models, coefficients)
    plt.title("Danceability coefficient across model specifications")
    plt.ylabel("Coefficient on Danceability")
    plt.ylim(0, max(coefficients) * 1.25)
    plt.grid(axis="y", alpha=0.3)

    for bar, coef in zip(bars, coefficients):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.25,
            f"{coef:.2f}",
            ha="center",
            va="bottom",
        )

    plt.tight_layout()
    plt.savefig(OUT_DIR / "coefficients_models.png", dpi=200)
    plt.close()


def plot_danceability_distribution(df: pd.DataFrame) -> None:
    data = df["danceability"].dropna()
    median_value = data.median()

    plt.figure(figsize=(9, 5))
    plt.hist(data, bins=40, alpha=0.85)
    plt.axvline(median_value, linestyle="--", linewidth=2)
    plt.title("Distribution of Danceability")
    plt.xlabel("Danceability")
    plt.ylabel("Number of songs")
    plt.xlim(0, 1)
    plt.grid(axis="y", alpha=0.3)
    plt.text(median_value + 0.01, plt.ylim()[1] * 0.9, f"Median = {median_value:.3f}")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "danceability_distribution.png", dpi=200)
    plt.close()


def plot_top_genres(df: pd.DataFrame, top_n: int = 15) -> None:
    # Split multi-genre strings such as "acoustic;j-pop;singer-songwriter" into individual genres.
    genres = df["track_genre"].dropna().astype(str).str.split(";").explode()
    counts = genres.value_counts().head(top_n).sort_values()

    plt.figure(figsize=(9, 6))
    plt.barh(counts.index, counts.values)
    plt.title(f"Top {top_n} genres by number of appearances")
    plt.xlabel("Number of appearances")
    plt.ylabel("Genre")
    plt.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "top_genres.png", dpi=200)
    plt.close()


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    coefficients = compute_model_coefficients(df)
    plot_simple_scatter(df)
    plot_log_scatter(df)
    plot_coefficients(coefficients)
    plot_danceability_distribution(df)
    plot_top_genres(df)
    labels = ["Simple", "Audio controls", "Full + genre FE"]
    print("Danceability coefficients (computed from data):")
    for label, coef in zip(labels, coefficients):
        print(f"  {label:>16}: {coef:.2f}")
    print(f"Saved graph files to: {OUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
