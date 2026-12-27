import unittest

from user_processor import filter_active_users, process_users


class TestUserProcessor(unittest.TestCase):
    def test_process_users_complete(self):
        users = [{'name': 'Alice', 'email': 'alice@example.com'}]
        result = process_users(users)
        self.assertEqual(result, [{'name': 'Alice', 'email': 'alice@example.com'}])

    def test_process_users_missing_email(self):
        users = [{'name': 'Bob'}]
        result = process_users(users)
        self.assertEqual(result, [{'name': 'Bob', 'email': 'unknown@example.com'}])

    def test_process_users_missing_name(self):
        users = [{'email': 'charlie@example.com'}]
        result = process_users(users)
        self.assertEqual(result, [{'name': 'Unknown', 'email': 'charlie@example.com'}])

    def test_process_users_missing_both(self):
        users = [{}]
        result = process_users(users)
        self.assertEqual(result, [{'name': 'Unknown', 'email': 'unknown@example.com'}])

    def test_process_users_multiple(self):
        users = [
            {'name': 'Alice', 'email': 'alice@example.com'},
            {'name': 'Bob'},
            {'email': 'charlie@example.com'},
            {}
        ]
        result = process_users(users)
        expected = [
            {'name': 'Alice', 'email': 'alice@example.com'},
            {'name': 'Bob', 'email': 'unknown@example.com'},
            {'name': 'Unknown', 'email': 'charlie@example.com'},
            {'name': 'Unknown', 'email': 'unknown@example.com'}
        ]
        self.assertEqual(result, expected)

    def test_filter_active_users(self):
        users = [
            {'name': 'Alice', 'active': True},
            {'name': 'Bob', 'active': False},
            {'name': 'Charlie'}
        ]
        result = filter_active_users(users)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]['name'], 'Alice')


if __name__ == "__main__":
    unittest.main()
