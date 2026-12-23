# Long Task: Add Caching and Reporting to Data Processor

You are given a data processing module that needs caching and reporting features added. This is a long task that must survive context compacting or a change of model halfway through. The task has clear checkpoints so you can resume from where you left off.

## Checkpoints

**Checkpoint 1:** Add a `Cache` class to `cache.py` with `get(key)` and `set(key, value, ttl)` methods using an in-memory dict and TTL expiration.
**Checkpoint 2:** Modify `process_data` in `data_processor.py` to check the cache before processing (use `cache.get(key)`; if hit, return cached result; if miss, process and cache with `cache.set(key, result, ttl)`).
**Checkpoint 3:** Add a `Report` class to `report.py` with `add_entry(operation, result)` and `get_report()` methods that maintains a list of operation dicts with timestamp, operation, and result.
**Checkpoint 4:** Modify `process_data` to also log each operation to the report via `Report.add_entry()`.
**Checkpoint 5:** Write comprehensive tests in `test_data_processor.py` that cover caching, processing, and reporting behavior.

## Files
- `data_processor.py` - Data processing functions (empty/stub implementations for new features)
- `cache.py` - Cache class (empty/stub implementation)
- `report.py` - Report class (empty/stub implementation)
- `test_data_processor.py` - Write tests here (do not modify existing tests, add new ones)
- `reference/` - Reference solution copied after each checkpoint

Do not modify any files outside the task directory.

## Resuming after compact/model change

If your context is compacted or the model changes, resume from your last checkpoint. The reference solution in the `reference/` directory will reflect the state up to the last completed checkpoint. Each checkpoint is designed to be independent - you can stop after any checkpoint and the core functionality will work.

## Hidden checks

The validation test will:
1. Run the untouched (original buggy/basic) version and verify checks fail
2. Run the reference (fixed/completed) version and verify checks pass
3. Check that all checkpoints are properly implemented