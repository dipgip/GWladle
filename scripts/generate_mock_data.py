"""
Generate the synthetic chains used by the example notebooks.

    python scripts/generate_mock_data.py            # writes to ./data/mock
    python scripts/generate_mock_data.py --out somewhere/else
"""
import argparse
from pathlib import Path

from gwladle.mock import write_hypermodel_run, write_realization_batch


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/mock", help="output directory")
    ap.add_argument("--odds", type=float, default=3.0, help="true HD:CURN odds ratio for the HyperModel run")
    ap.add_argument("--realizations", type=int, default=30, help="number of realizations in the batch")
    args = ap.parse_args()

    out = Path(args.out)
    hm = write_hypermodel_run(out / "hypermodel_curn_vs_hd", odds_ratio=args.odds)
    print(f"HyperModel run      -> {hm}  (true odds ratio = {args.odds})")
    write_realization_batch(out / "realizations", n_realizations=args.realizations,
                            biased_realizations=(7,))
    print(f"Realization batch   -> {out / 'realizations'}  ({args.realizations} runs, sim_007 deliberately biased)")


if __name__ == "__main__":
    main()
