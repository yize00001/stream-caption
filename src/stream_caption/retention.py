"""Opt-in cleanup of old caption sessions only."""
import re
import stat
import time
from collections import defaultdict

_SESSION = re.compile(r'([0-9]{8}_[0-9]{6}_[0-9]{6})\.(?:log|diagnostics\.jsonl)')


def prune_logs(folder, days, mib):
    if not (days or mib):
        return
    now = time.time()
    sessions = defaultdict(list)
    try:
        root = folder.lstat()
        if (stat.S_ISLNK(root.st_mode)
                or getattr(root, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
            return
        for path in folder.iterdir():
            match = _SESSION.fullmatch(path.name)
            if match and not path.is_symlink() and path.is_file():
                sessions[match[1]].append((path, path.stat()))
    except OSError:
        print("[WARN] Could not inspect log archive")
        return
    total = sum(st.st_size for group in sessions.values() for _, st in group)

    def newest(group):
        return max(st.st_mtime for _, st in group)

    for group in sorted(sessions.values(), key=newest):
        age = (now - newest(group)) / 86400
        if age < 1 or not ((days and age >= days) or (mib and total > mib * 1024**2)):
            continue
        try:
            if any(path.is_symlink() or path.stat() != st for path, st in group):
                continue
            for path, st in group:
                path.unlink()
                total -= st.st_size
        except OSError:
            print("[WARN] Could not remove archived caption log")
