"""
Standalone Test Runner for LOCMEM V1 test suite.
Executes all test functions in tests/ and reports results.
"""

import sys
import inspect
import tempfile
import traceback
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

def run_all_tests():
    tests_dir = PROJECT_ROOT / "tests"
    test_files = sorted(tests_dir.glob("test_*.py"))

    total_tests = 0
    passed_tests = 0
    failed_tests = 0
    failures = []

    print(f"=== LOCMEM V1 Test Suite ===")
    print(f"Discovered {len(test_files)} test modules in {tests_dir}\n")

    for tf in test_files:
        module_name = f"tests.{tf.stem}"
        try:
            mod = __import__(module_name, fromlist=["*"])
        except Exception as e:
            print(f"[ERROR] Failed to import {module_name}: {e}")
            traceback.print_exc()
            failed_tests += 1
            failures.append((module_name, "import", str(e)))
            continue

        test_funcs = [
            (name, func) for name, func in inspect.getmembers(mod, inspect.isfunction)
            if name.startswith("test_")
        ]

        print(f"-> Running {tf.name} ({len(test_funcs)} tests)")

        for name, func in test_funcs:
            total_tests += 1
            sig = inspect.signature(func)
            try:
                if "tmp_path" in sig.parameters:
                    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
                        func(Path(tmpdir))
                        import gc
                        gc.collect()
                else:
                    func()
                print(f"   [PASS] {name}")
                passed_tests += 1
            except Exception as e:
                print(f"   [FAIL] {name}: {e}")
                traceback.print_exc()
                failed_tests += 1
                failures.append((module_name, name, str(e)))

    print("\n" + "=" * 40)
    print(f"Total: {total_tests} | Passed: {passed_tests} | Failed: {failed_tests}")
    print("=" * 40)

    if failed_tests > 0:
        print("\nFailures:")
        for mod, name, err in failures:
            print(f"  - {mod}.{name}: {err}")
        sys.exit(1)
    else:
        print("\nAll unit and integration tests passed successfully!")

if __name__ == "__main__":
    run_all_tests()
