"""Run the suite and save the observed results for the report."""
import json
import unittest
from pathlib import Path

class RecordedResult(unittest.TextTestResult):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.records = []
    def addSuccess(self, test):
        super().addSuccess(test)
        self.records.append({"test": test.id().split(".")[-1], "result": "Pass"})
    def addFailure(self, test, err):
        super().addFailure(test, err)
        self.records.append({"test": test.id().split(".")[-1], "result": "Fail"})
    def addError(self, test, err):
        super().addError(test, err)
        self.records.append({"test": test.id().split(".")[-1], "result": "Error"})

if __name__ == "__main__":
    suite = unittest.defaultTestLoader.discover("tests")
    result = unittest.TextTestRunner(verbosity=2, resultclass=RecordedResult).run(suite)
    folder = Path("artifacts")
    folder.mkdir(exist_ok=True)
    (folder / "tests.json").write_text(json.dumps(result.records, indent=2), encoding="utf-8")
    raise SystemExit(0 if result.wasSuccessful() else 1)
