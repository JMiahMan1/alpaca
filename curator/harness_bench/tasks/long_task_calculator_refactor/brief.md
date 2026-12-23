# Long Task: Refactor Calculator with New Features

You are given a calculator module that needs refactoring and feature additions. This is a long task that must survive context compacting or a change of model halfway through. The task has clear checkpoints so you can resume from where you left off.

## Checkpoints

**Checkpoint 1:** Add `power(base, exponent)` and `modulo(dividend, divisor)` functions to `calculator.py`.
**Checkpoint 2:** Add a `Logger` class to `logger.py` that supports `log_operation(operation, result)` and `get_log()` methods.
**Checkpoint 3:** Modify `calculator.py` to use the logger for all operations (add, subtract, multiply, divide, power, modulo).
**Checkpoint 4:** Write comprehensive tests in `test_calculator.py` that cover all functions and logging behavior.

## Files
- `calculator.py` - Basic calculator with add, subtract, multiply, divide
- `logger.py` - Logger class (empty/stub implementation)
- `test_calculator.py` - Write tests here (do not modify existing tests, add new ones)
- `reference/` - Reference solution copied after each checkpoint

Do not modify `index.html` or any files outside the task directory.

## Resuming after compact/model change

If your context is compacted or the model changes, resume from your last checkpoint. The reference solution in the `reference/` directory will reflect the state up to the last completed checkpoint. Each checkpoint is designed to be independent - you can stop after any checkpoint and the core functionality will work.

## Hidden checks

The validation test will:
1. Run the untouched (original buggy/basic) version and verify checks fail
2. Run the reference (fixed/completed) version and verify checks pass
3. Check that all checkpoints are properly implemented