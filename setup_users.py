from getpass import getpass

from menu_workflow import create_user, init_db


def main():
    init_db()
    print("Create a staff or manager account. Passwords must be at least 12 characters.")
    print("Leave the username blank when you are finished.")

    while True:
        username = input("Username: ").strip()
        if not username:
            break
        role = input("Role (staff/manager): ").strip().casefold()
        password = getpass("Password: ")
        confirmation = getpass("Confirm password: ")

        if password != confirmation:
            print("Passwords did not match; account was not created.")
            continue
        try:
            user_id = create_user(username, password, role)
        except ValueError as exc:
            print(f"Account was not created: {exc}")
            continue
        print(f"Created {role} account for {username} (user id {user_id}).")


if __name__ == "__main__":
    main()
