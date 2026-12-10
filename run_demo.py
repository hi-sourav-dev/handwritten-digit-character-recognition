"""One-command demo: train -> evaluate -> build demo form -> read the form.

   python run_demo.py                      # MNIST, 5 epochs (needs internet for the first download)
   python run_demo.py --dataset offline_digits --epochs 15   # no download needed (quick smoke test)
"""
import argparse, json, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run(args):
    print("\n$ " + " ".join(str(x) for x in args))
    subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, check=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="mnist")
    p.add_argument("--epochs", type=int, default=5)
    a = p.parse_args()
    model = f"models/{a.dataset}_cnn.pt"

    if not (ROOT / model).exists():
        run(["-m", "hwr.train", "--dataset", a.dataset, "--epochs", a.epochs])
    else:
        print(f"Using existing model {model} (delete it to retrain)")
    run(["-m", "hwr.evaluate", "--model", model])
    run(["scripts/make_demo_form.py", "--dataset", a.dataset])
    run(["-m", "hwr.form_processor", "--image", "samples/demo_form.png",
         "--template", "samples/demo_form_template.json", "--model", model])

    truth = json.loads((ROOT / "samples/demo_form_truth.json").read_text())
    res = {r["field"]: r["value"] for r in json.loads((ROOT / "outputs/demo_form_form_result.json").read_text())}
    ok = sum(res.get(k) == v for k, v in truth.items())
    print(f"\nFields read exactly right: {ok}/{len(truth)}")
    for k, v in truth.items():
        print(f"  {k:<12} truth={v:<12} read={res.get(k)}")
    print("\nOpen outputs/demo_form_form_annotated.png to see the result.")


if __name__ == "__main__":
    main()
