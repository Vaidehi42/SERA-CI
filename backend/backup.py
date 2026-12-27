"""
Consistent SQLite backup / restore for SERA·CI.

Examples (run from the project root, with the same Python environment):
  python backend/backup.py backup
  python backend/backup.py backup --db /var/lib/sera-ci/sera.sqlite3 --out /safe/sera-before-upgrade.sqlite3
  python backend/backup.py restore data/backups/sera-20260101-120000-000000.sqlite3 --yes

Backup uses SQLite's online backup API, so it captures committed WAL data and
is safe to run while the server is running. Restore must be performed with the
SERA-CI service stopped; it validates the backup, saves the current database to
a pre-restore file first, then atomically replaces the target database and
removes stale -wal/-shm/-journal sidecar files. The session secret
(data/secret.key or SERA_SECRET_KEY) is not part of the SQLite file.
"""
import argparse
import datetime
import os
import shutil
import sqlite3
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config  # noqa: E402

REQUIRED_TABLES = {"users", "cases", "reviews", "consents", "audit_log"}


def _utc_stamp():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d-%H%M%S-%f")


def _default_backup_dir():
    return os.path.join(config.DATA_DIR, "backups")


def verify_database(path):
    """Check SQLite integrity and that the file looks like a SERA·CI database."""
    path = os.path.abspath(path)
    if not os.path.isfile(path):
        raise FileNotFoundError("Database file not found: %s" % path)
    conn = sqlite3.connect(path, timeout=15)
    try:
        row = conn.execute("PRAGMA integrity_check").fetchone()
        if not row or str(row[0]).lower() != "ok":
            detail = row[0] if row else "unknown"
            raise ValueError("Database integrity check failed: %s" % detail)
        tables = {r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'")}
    except sqlite3.DatabaseError as e:
        raise ValueError("Not a valid SQLite database: %s" % e) from e
    finally:
        conn.close()
    missing = sorted(REQUIRED_TABLES - tables)
    if missing:
        raise ValueError("Not a SERA·CI database (missing tables: %s)." % ", ".join(missing))
    return {"tables": sorted(tables)}


def backup_database(db_path=None, out_path=None):
    """Create a consistent backup; returns {'path', 'bytes'}."""
    db_path = os.path.abspath(db_path or config.DB_PATH)
    if not os.path.isfile(db_path):
        raise FileNotFoundError("Database file not found: %s" % db_path)
    if out_path is None:
        out_path = os.path.join(_default_backup_dir(), "sera-%s.sqlite3" % _utc_stamp())
    out_path = os.path.abspath(out_path)
    if os.path.exists(out_path):
        raise FileExistsError("Backup path already exists: %s" % out_path)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

    src = sqlite3.connect(db_path, timeout=15)
    try:
        dest = sqlite3.connect(out_path)
        try:
            src.backup(dest, pages=-1)
        finally:
            dest.close()
    except Exception:
        try:
            os.remove(out_path)
        except OSError:
            pass
        raise
    finally:
        src.close()

    try:
        os.chmod(out_path, 0o600)
    except OSError:
        pass
    try:
        verify_database(out_path)
    except Exception:
        try:
            os.remove(out_path)
        except OSError:
            pass
        raise
    return {"path": out_path, "bytes": os.path.getsize(out_path)}


def restore_database(backup_path, db_path=None, yes=False):
    """Replace the database with a verified backup. Stop the server first."""
    backup_path = os.path.abspath(backup_path)
    db_path = os.path.abspath(db_path or config.DB_PATH)
    if os.path.normcase(backup_path) == os.path.normcase(db_path):
        raise ValueError("Backup file and target database are the same file.")
    verify_database(backup_path)
    if not yes:
        raise PermissionError(
            "Restore not confirmed. Stop the SERA-CI server, then re-run with --yes.")

    parent = os.path.dirname(db_path) or "."
    os.makedirs(parent, exist_ok=True)

    # Keep the current database if it can be read, so a mistaken restore is reversible.
    safety = None
    if os.path.exists(db_path):
        safety_dir = os.path.join(parent, "backups")
        os.makedirs(safety_dir, exist_ok=True)
        candidate = os.path.join(safety_dir, "pre-restore-%s.sqlite3" % _utc_stamp())
        try:
            safety = backup_database(db_path, candidate)["path"]
        except Exception:
            if os.path.exists(candidate):
                try:
                    os.remove(candidate)
                except OSError:
                    pass
            safety = None

    tmp = os.path.join(parent, ".%s.restore-%s.tmp" % (os.path.basename(db_path), _utc_stamp()))
    try:
        shutil.copy2(backup_path, tmp)
        for suffix in ("-wal", "-shm", "-journal"):
            stale = db_path + suffix
            if os.path.exists(stale):
                os.remove(stale)
        os.replace(tmp, db_path)
        for suffix in ("-wal", "-shm", "-journal"):
            stale = db_path + suffix
            if os.path.exists(stale):
                os.remove(stale)
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass

    try:
        os.chmod(db_path, 0o600)
    except OSError:
        pass
    try:
        verify_database(db_path)
    except Exception:
        if safety and os.path.exists(safety):
            shutil.copy2(safety, db_path)
        raise
    return {
        "path": db_path,
        "restoredFrom": backup_path,
        "safetyBackup": safety,
        "bytes": os.path.getsize(db_path),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="SERA·CI SQLite backup and restore tool")
    sub = parser.add_subparsers(dest="command", required=True)

    p_backup = sub.add_parser("backup", help="create a consistent backup (safe while server runs)")
    p_backup.add_argument("--db", default=None,
                          help="source database path (default: SERA_DB or data/sera.sqlite3)")
    p_backup.add_argument("--out", default=None,
                          help="backup file path (default: data/backups/sera-<UTC>.sqlite3)")

    p_restore = sub.add_parser("restore", help="restore a backup (stop the server first)")
    p_restore.add_argument("backup", help="backup file to restore")
    p_restore.add_argument("--db", default=None,
                           help="target database path (default: SERA_DB or data/sera.sqlite3)")
    p_restore.add_argument("--yes", action="store_true",
                           help="confirm replacing the database (stop the server first)")

    args = parser.parse_args(argv)
    try:
        if args.command == "backup":
            result = backup_database(args.db, args.out)
            print("Backup created: %s (%d bytes)" % (result["path"], result["bytes"]))
        elif args.command == "restore":
            result = restore_database(args.backup, args.db, yes=args.yes)
            if result["safetyBackup"]:
                print("Previous database saved to: %s" % result["safetyBackup"])
            print("Restored %s from %s" % (result["path"], result["restoredFrom"]))
    except Exception as e:  # noqa: BLE001
        print("Error: %s" % e, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
