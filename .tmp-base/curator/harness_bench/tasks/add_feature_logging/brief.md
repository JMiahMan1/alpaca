# Add Logging Feature to Data Processor

You are given a data processing module. You need to add a logging feature that tracks all operations performed.

## Files
- `data_processor.py` - Contains data processing functions
- `test_data_processor.py` - Tests including tests for the new logging feature

## Task
Add a logging system to `data_processor.py`:
1. Add a `LogEntry` class or dataclass with fields: timestamp, operation, input_data, result
2. Add a global `operation_log` list that stores LogEntry objects
3. Modify `process_data` and `transform_data` to log their operations
4. Add a `get_log()` function that returns a copy of the operation log
5. Add a `clear_log()` function that clears the operation log

The test file already contains tests for these new features. Do not modify the test file.

All tests must pass after your changes.