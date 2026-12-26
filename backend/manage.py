"""
Small command-line tool for managing SERA·CI officer accounts.

Examples (run from the project root):
  python backend/manage.py create-user dsouza --name "Insp. D'Souza" --role officer
  python backend/manage.py create-user admin --role admin
  python backend/manage.py set-password dsouza
  python backend/manage.py list-users
"""
import argparse
import getpass
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config  # noqa: E402
import database  # noqa: E402


def _read_password(args):
    if args.password:
        return args.password
    first = getpass.getpass("Password (min 8 characters): ")
    second = getpass.getpass("Repeat password: ")
    if first != second:
        raise SystemExit("Passwords do not match.")
    return first


def main(argv=None):
    parser = argparse.ArgumentParser(description="SERA·CI account and database tool")
    sub = parser.add_subparsers(dest="command", required=True)

    p_create = sub.add_parser("create-user", help="create an officer/supervisor/admin account")
    p_create.add_argument("username")
    p_create.add_argument("--name", dest="display_name", default=None)
    p_create.add_argument("--role", default="officer", choices=list(database.ROLES))
    p_create.add_argument("--password", help="password (omit to be prompted - recommended)")

    p_pw = sub.add_parser("set-password", help="reset a user's password")
    p_pw.add_argument("username")
    p_pw.add_argument("--password", help="password (omit to be prompted - recommended)")

    sub.add_parser("list-users", help="list accounts")
    sub.add_parser("init-db", help="create the SQLite database file and tables")

    args = parser.parse_args(argv)
    database.init_db()
    try:
        if args.command == "create-user":
            uid = database.create_user(args.username, _read_password(args),
                                       display_name=args.display_name, role=args.role)
            print("Created user #%d (%s, role=%s)." % (uid, args.username, args.role))
        elif args.command == "set-password":
            database.set_password(args.username, _read_password(args))
            print("Password updated for %s." % args.username)
        elif args.command == "list-users":
            rows = database.list_users()
            if not rows:
                print("No users yet. Create one with: python backend/manage.py create-user <username> --role admin")
            for u in rows:
                print("#%(id)d  %(username)-20s %(role)-10s active=%(is_active)s  last_login=%(last_login_at)s" % u)
        elif args.command == "init-db":
            print("Database ready at %s" % config.DB_PATH)
    except ValueError as e:
        raise SystemExit("Error: %s" % e)


if __name__ == "__main__":
    main()
