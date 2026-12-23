import unittest

from string_utils import capitalize_words, count_vowels, is_palindrome, remove_duplicates, reverse_string


class TestStringUtils(unittest.TestCase):
    # reverse_string tests (should pass - no bug)
    def test_reverse_string_basic(self):
        self.assertEqual(reverse_string("hello"), "olleh")
        self.assertEqual(reverse_string(""), "")
        self.assertEqual(reverse_string("a"), "a")

    def test_reverse_string_special_chars(self):
        self.assertEqual(reverse_string("a!b@c"), "c@b!a")

    # count_vowels tests (BUG: counts 'y' as vowel)
    def test_count_vowels_basic(self):
        self.assertEqual(count_vowels("hello"), 2)  # e, o
        self.assertEqual(count_vowels("world"), 1)  # o

    def test_count_vowels_no_vowels(self):
        self.assertEqual(count_vowels("bcdfg"), 0)

    def test_count_vowels_y_not_counted(self):
        # This test should FAIL on buggy version (y counted as vowel)
        self.assertEqual(count_vowels("sky"), 0)  # y is not a vowel
        self.assertEqual(count_vowels("rhythm"), 0)
        self.assertEqual(count_vowels("YELLOW"), 2)  # E, O only

    def test_count_vowels_case_insensitive(self):
        self.assertEqual(count_vowels("AEIOU"), 5)
        self.assertEqual(count_vowels("aeiou"), 5)

    # is_palindrome tests (BUG: not case insensitive)
    def test_is_palindrome_basic(self):
        self.assertTrue(is_palindrome("racecar"))
        self.assertTrue(is_palindrome("level"))
        self.assertFalse(is_palindrome("hello"))

    def test_is_palindrome_case_insensitive(self):
        # This test should FAIL on buggy version (case sensitive)
        self.assertTrue(is_palindrome("Racecar"))
        self.assertTrue(is_palindrome("Level"))
        self.assertTrue(is_palindrome("A man a plan a canal Panama"))

    def test_is_palindrome_ignores_non_alnum(self):
        self.assertTrue(is_palindrome("A man, a plan, a canal: Panama"))

    # capitalize_words tests (BUG: multiple spaces)
    def test_capitalize_words_basic(self):
        self.assertEqual(capitalize_words("hello world"), "Hello World")

    def test_capitalize_words_multiple_spaces(self):
        # This test should FAIL on buggy version (multiple spaces collapsed)
        self.assertEqual(capitalize_words("hello   world"), "Hello   World")
        self.assertEqual(capitalize_words("  leading"), "  Leading")

    def test_capitalize_words_single_word(self):
        self.assertEqual(capitalize_words("hello"), "Hello")

    # remove_duplicates tests (BUG: removes all occurrences)
    def test_remove_duplicates_basic(self):
        self.assertEqual(remove_duplicates("hello"), "helo")

    def test_remove_duplicates_keep_first(self):
        # This test should FAIL on buggy version (removes all duplicates)
        self.assertEqual(remove_duplicates("abacabad"), "abcd")  # keep first a,b,c,d
        self.assertEqual(remove_duplicates("aabbcc"), "abc")

    def test_remove_duplicates_no_duplicates(self):
        self.assertEqual(remove_duplicates("abc"), "abc")

    def test_remove_duplicates_all_same(self):
        self.assertEqual(remove_duplicates("aaaa"), "a")


if __name__ == "__main__":
    unittest.main()
