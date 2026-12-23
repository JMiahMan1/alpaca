def process_users(users):
    """Process a list of user dictionaries."""
    results = []
    for user in users:
        # BUG: crashes if 'email' key is missing
        email = user['email']
        name = user.get('name', 'Unknown')
        results.append({'name': name, 'email': email})
    return results


def filter_active_users(users):
    """Filter users with active status."""
    return [u for u in users if u.get('active', False)]
