"""
Run the whole ML pipeline with ONE command, in the right order.
Stops immediately if any step fails.

Run from the project root:  python run_pipeline.py
Skip data generation (use existing raw data):  python run_pipeline.py --skip-generate
"""
import argparse
import subprocess
import sys
import time

STEPS = [
    ("Generate raw data",   [sys.executable, "src/generate_data.py"]),
    ("Clean data",          [sys.executable, "src/clean_data.py"]),
    ("Train/test split",    [sys.executable, "-m", "src.split_data"]),
    ("Tune + train model",  [sys.executable, "-m", "src.train"]),
    ("Evaluate on test",    [sys.executable, "-m", "src.evaluate"]),
    ("Predict new data",    [sys.executable, "-m", "src.predict",
                             "--input", "data/new/applicants.csv", "--output", "reports/predictions.csv"]),
    ("Run tests",           [sys.executable, "-m", "pytest", "-q"]),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-generate", action="store_true", help="use existing data/raw/loans.csv")
    args = parser.parse_args()

    steps = STEPS[1:] if args.skip_generate else STEPS
    total_start = time.time()

    for i, (name, cmd) in enumerate(steps, 1):
        print(f"\n{'=' * 60}\n[{i}/{len(steps)}] {name}\n{'=' * 60}")
        start = time.time()
        result = subprocess.run(cmd)
        if result.returncode != 0:
            print(f"\nFAILED at step: {name}")
            sys.exit(1)
        print(f"-> done in {time.time() - start:.1f}s")

    print(f"\nPIPELINE FINISHED in {time.time() - total_start:.1f}s")


if __name__ == "__main__":
    main()