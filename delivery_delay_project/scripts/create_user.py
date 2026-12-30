"""Create (or reset the password of) a user in the database. Run it yourself, on your own computer.

    export DATABASE_URL="postgresql://...sslmode=require"      (Windows PowerShell: $env:DATABASE_URL="...")
    python scripts/create_user.py admin Admin
    python scripts/create_user.py priya Staff
    python scripts/create_user.py admin Admin --reset      # set a new password for an existing user

The password is typed at a hidden prompt, so it never appears in your shell history, in Git or in this chat.
"""
import argparse
import getpass
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from services.store import get_store  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("username")
    ap.add_argument("role", choices=["Admin", "Staff"])
    ap.add_argument("--reset", action="store_true", help="change the password of an existing user")
    args = ap.parse_args()

    store = get_store()
    if store is None:
        sys.exit("DATABASE_URL is not set. Copy it from your database provider first.")
    password = getpass.getpass("Password (min 8 characters): ")
    if password != getpass.getpass("Repeat password: "):
        sys.exit("The two passwords are different.")
    try:
        if args.reset:
            store.set_password(args.username, password)
            print(f"Password updated for {args.username}.")
        else:
            store.create_user(args.username, password, args.role)
            print(f"Created {args.role} user '{args.username.lower()}'.")
    except ValueError as e:
        sys.exit(str(e))


if __name__ == "__main__":
    main()
