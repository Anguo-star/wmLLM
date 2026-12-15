"""Offline sensitivity audit on the four public PiPER development layouts.

Only this diagnostic reads collision geometry. The reference policy receives the
standard observation. Keep nominal reset and command timing fixed across trials.
"""

import argparse
import json
from pathlib import Path

from r2s2r.code_policy.contract import load_contract
from r2s2r.code_policy.evaluate import load_backend

from wmllm.env.inspatio.audit import trial


def run(root):
    contract, _ = load_contract(root)
    cases = json.loads((root / "assets/cases_public_dev.json").read_text())["cases"]
    results = []
    for c in cases:
        actions = []
        for variant in ["reference", "dt2", "dt1", "open", "mass80", "mass120"]:
            env = load_backend(root, contract)
            try:
                record = trial(root, contract, env, c, variant, actions)
                results.append(record)
                print(c["case_id"], variant, record["success"], flush=True)
            finally:
                env.close()
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(run(args.task.resolve()), indent=2) + "\n")
