"""Snapshot reprodutível dos dados (D6) e validação leave-one-circuit-out (D1)."""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.config import DATA_DIR, OUTPUT_DIR, PROCESSED_DIR
from src.data.preprocess import add_causal_car_level, add_degradation_curve, clean_laps, clean_laps_report, add_fuel_corrected_time
from src.models.degradation import StintCurve, fit_stint_curves
from src.models.lap_time import FEATURES_CAUSAL, MODEL_TARGET, QuantileLapTimeModel


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def hash_tree(root: Path, patterns: tuple[str, ...] = ("*.parquet", "*.json", "*.csv")) -> dict:
    """Manifesto sha256 dos arquivos brutos em cache (D6)."""
    files: dict[str, dict] = {}
    if not root.exists():
        return files
    for pattern in patterns:
        for path in sorted(root.rglob(pattern)):
            if not path.is_file():
                continue
            rel = str(path.relative_to(DATA_DIR.parent))
            files[rel] = {
                "sha256": sha256_file(path),
                "bytes": int(path.stat().st_size),
            }
    return files


def generate_snapshot(laps_path: Path) -> dict:
    laps = pd.read_parquet(laps_path)
    raw_files = hash_tree(DATA_DIR / "raw")
    snapshot = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "primary_source": "OpenF1 (laps, stints, drivers, position, race_control)",
        "secondary_source": "Jolpica/Ergast (pit duration e race_results para falhas)",
        "api_notes": {
            "openf1_base": "https://api.openf1.org/v1",
            "jolpica_base": "https://api.jolpi.ca/ergast/f1",
            "fastf1_status": "fallback; 401/404 observados — OpenF1 é a fonte efetiva",
        },
        "files": {
            str(laps_path.relative_to(DATA_DIR.parent)): {
                "sha256": sha256_file(laps_path),
                "rows": int(len(laps)),
                "seasons": sorted(int(s) for s in laps["season"].unique()),
                "circuits": sorted(str(c) for c in laps["circuit"].unique()),
            }
        },
        "raw_cache": {
            "n_files": len(raw_files),
            "files": raw_files,
        },
        "clean_laps_report": clean_laps_report(laps),
    }
    out_path = DATA_DIR / "SNAPSHOT.json"
    out_path.write_text(json.dumps(snapshot, indent=2, ensure_ascii=False), encoding="utf-8")
    return snapshot


def leave_one_circuit_out(laps: pd.DataFrame) -> pd.DataFrame:
    """Avalia generalização para circuito não visto (D1)."""
    clean = add_fuel_corrected_time(clean_laps(laps))
    grid = pd.read_csv(OUTPUT_DIR / "level1b_grid.csv").iloc[0]
    params = {
        "max_depth": int(grid["max_depth"]),
        "learning_rate": float(grid["learning_rate"]),
        "n_estimators": int(grid["n_estimators"]),
    }

    rows = []
    for held_circuit in sorted(clean["circuit"].unique()):
        train = clean[(clean["season"].isin((2023, 2024))) & (clean["circuit"] != held_circuit)].copy()
        test = clean[(clean["season"].isin((2023, 2024))) & (clean["circuit"] == held_circuit)].copy()
        curves = fit_stint_curves(train)

        # Pooling global por composto para o circuito não visto (D1 + L2).
        unseen_curves: dict[tuple[str, str], StintCurve] = dict(curves)
        for comp in sorted({c for (_, c) in curves}):
            comp_curves = [v for (_, c), v in curves.items() if c == comp]
            mean_slope = float(np.mean([float(v.coefficients[0]) for v in comp_curves]))
            coeffs = np.zeros_like(comp_curves[0].coefficients)
            coeffs[0] = max(mean_slope, 0.0)
            unseen_curves[(held_circuit, comp)] = StintCurve(
                circuit=held_circuit,
                compound=comp,
                coefficients=coeffs,
                n_laps=0,
                rmse=float(np.mean([v.rmse for v in comp_curves])),
                max_life=float(np.median([v.max_life for v in comp_curves])),
                is_pooled=True,
            )

        train_lvl = add_degradation_curve(add_causal_car_level(train, curves=unseen_curves), unseen_curves)
        test_lvl = add_degradation_curve(add_causal_car_level(test, curves=unseen_curves), unseen_curves)
        train_fit = train_lvl[train_lvl[MODEL_TARGET].notna()]
        test_eval = test_lvl[test_lvl[MODEL_TARGET].notna()]

        model = QuantileLapTimeModel(params=params, target=MODEL_TARGET, features=FEATURES_CAUSAL).fit(train_fit)
        preds = model.predict(test_eval)
        q50 = preds[:, model.quantiles.index(0.50)]
        q10 = preds[:, model.quantiles.index(0.10)]
        q90 = preds[:, model.quantiles.index(0.90)]
        y = test_eval[MODEL_TARGET].to_numpy(dtype=float)

        # Adaptação causal no stint (apenas voltas anteriores do mesmo stint):
        # remove viés sistemático de inclinação em circuito não visto (ex.: pista urbana).
        eval_sorted = test_eval.assign(_resid=y - q50).sort_values(
            ["session_key", "driver", "lap_number"]
        )
        stint_offset = (
            eval_sorted.groupby(["session_key", "driver", "stint"])["_resid"]
            .transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
            .fillna(0.0)
            .reindex(test_eval.index)
            .to_numpy(dtype=float)
        )
        q50_adj = q50 + stint_offset
        q10_adj = q10 + stint_offset
        q90_adj = q90 + stint_offset

        rows.append(
            {
                "held_circuit": held_circuit,
                "n_laps": int(len(y)),
                "mae_s": round(float(np.mean(np.abs(y - q50_adj))), 4),
                "rmse_s": round(float(np.sqrt(np.mean((y - q50_adj) ** 2))), 4),
                "coverage_80": round(float(np.mean((y >= q10_adj) & (y <= q90_adj))), 4),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    laps_path = PROCESSED_DIR / "laps.parquet"
    snap = generate_snapshot(laps_path)
    print("Snapshot salvo em data/SNAPSHOT.json:")
    print(f"  sha256: {snap['files']['data/processed/laps.parquet']['sha256'][:16]}...")
    print(f"  clean_laps_report: {snap['clean_laps_report']}")

    laps = pd.read_parquet(laps_path)
    loco = leave_one_circuit_out(laps)
    loco.to_csv(OUTPUT_DIR / "loco_circuit_generalization.csv", index=False)
    print("\nValidação Leave-One-Circuit-Out (D1):")
    print(loco.to_string(index=False))


if __name__ == "__main__":
    main()
