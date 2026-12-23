def reverse_string(s: str) -> str:
    """Reverse a string."""
    return s[::-1]


def count_vowels(s: str) -> int:
    """Count vowels in a string."""
    vowels = 'aeiouAEIOU'  # FIXED: 'y' removed
    return sum(1 for c in s if c in vowels)


def is_palindrome(s: str) -> bool:
    """Check if a string is a palindrome."""
    cleaned = ''.join(c.lower() for c in s if c.isalnum())  # FIXED: lowercased
    return cleaned == cleaned[::-1]


def capitalize_words(s: str) -> str:
    """Capitalize each word in a string."""
    import re
    # FIXED: use regex to preserve whitespace
    return re.sub(r'\S+', lambda m: m.group(0).capitalize(), s)


def remove_duplicates(s: str) -> str:
    """Remove duplicate characters, keeping first occurrence."""
    seen = set()
    result = []
    for c in s:
        if c not in seen:
            seen.add(c)
            result.append(c)
    return ''.join(result)
