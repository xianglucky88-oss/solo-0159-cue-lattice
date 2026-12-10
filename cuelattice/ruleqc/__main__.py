"""``python -m cuelattice.ruleqc`` runs the bounded rule-QC demonstration."""
from .demo import rule_qc

if __name__ == "__main__":
    import json

    print(json.dumps({"workflow": "rule_qc", "result": rule_qc()},
                     ensure_ascii=False, allow_nan=False))
