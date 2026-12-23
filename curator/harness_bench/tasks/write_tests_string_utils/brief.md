# Write Tests to Catch Planted Bugs in String Utilities

You are given a string utilities module with several functions. Some of these functions have deliberately planted bugs. Your task is to write comprehensive tests that catch these bugs.

## Files
- `string_utils.py` - Contains string utility functions (some have bugs)
- `test_string_utils.py` - Write your tests here

## Task
Write tests in `test_string_utils.py` that:
1. Test normal/expected behavior for each function
2. Test edge cases (empty strings, single characters, special characters)
3. **Catch the planted bugs** - the tests should FAIL on the current buggy implementation

The bugs are:
- `reverse_string`: works correctly
- `count_vowels`: incorrectly counts 'y' as a vowel
- `is_palindrome`: doesn't handle case insensitivity
- `capitalize_words`: doesn't handle multiple spaces correctly
- `remove_duplicates`: removes ALL occurrences instead of keeping first

Your tests should be comprehensive enough to catch all these bugs. The test file will be run against both the buggy version and a fixed reference version - your tests must fail on the buggy version and pass on the fixed version.