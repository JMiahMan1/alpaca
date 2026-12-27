# Fix Null Pointer Bug in User Processor

You are given a small Python project with a bug. The `process_users` function in `user_processor.py` crashes when a user dictionary is missing the 'email' key.

## Files
- `user_processor.py` - Contains the buggy `process_users` function
- `test_user_processor.py` - Has a failing test that demonstrates the bug

## Task
Fix the bug in `user_processor.py` so that all tests pass. The function should handle missing 'email' keys gracefully by using a default value of "unknown@example.com". Do not modify the test file.

The test file will be run after your changes to verify the fix.