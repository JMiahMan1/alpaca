def reverse_string(s: str) -> str:
    """Reverse a string."""
    return s[::-1]


def count_vowels(s: str) -> int:
    """Count vowels in a string."""
    vowels = 'aeiouAEIOU'  # vowels: a, e, i, o, u (not y)
    return sum(1 for c in s if c in vowels)


def is_palindrome(s: str) -> bool:
    """Check if a string is a palindrome."""
    cleaned = ''.join(c for c in s if c.isalnum()).lower()  # lowercased and alnum-only
    return cleaned == cleaned[::-1]


def capitalize_words(s: str) -> str:
    """Capitalize each word in a string."""
    words = s.split(' ')  # split on single spaces
    return ' '.join(w.capitalize() for w in words)


def remove_duplicates(s: str) -> str:
    """Remove duplicate characters, keeping first occurrence."""
    seen = set()
    result = []
    for c in s:
        if c not in seen:
            seen.add(c)
            result.append(c)
    return ''.join(result)
