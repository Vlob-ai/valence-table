"""Fail closed on private identifiers, local paths, secrets and non-text files."""
import argparse
import os
from pathlib import Path
import re
import subprocess
import sys
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
RULES = {
    "local path": r"(?i)(?<![a-z])[a-z]:[\\/]|/(?:home|Users|root|mnt|private/var)/|\\\\[^\\\s]+\\(?:Users|home)\\",
    "email": r"(?i)[\w.+-]+@[\w.-]+\.[a-z]{2,}",
    "access key": r"(?i)(?:gh[pousr]_|github_pat_|sk-[a-z]*-?|xox[baprs]-|AKIA|hf_)[a-z0-9_-]{16,}",
    "credential": r"""(?i)\b(?:api[_-]?key|password|secret|token|authorization)["']?\s*[:=]\s*["']?(?:bearer\s+)?[A-Za-z0-9._/+~-]{12,}""",
    "private key": r"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----",
}
NOREPLY = "@users.noreply.github.com>"
PUBLIC_IDENTITY = "valence-table contributors <noreply" + NOREPLY


def patterns(terms):
    rules = {label: re.compile(pattern) for label, pattern in RULES.items()}
    if terms:
        alternatives = "|".join(re.escape(term) for term in terms)
        rules["denied identifier"] = re.compile(
            r"(?<![^\W_])(?:" + alternatives + r")(?![^\W_])", re.I)
    return rules


def inspect(data, rules):
    try:
        content = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return [(0, "non-UTF8 file")]
    if "\0" in content:
        return [(0, "binary file")]
    return [(number, name)
            for number, line in enumerate(unicodedata.normalize("NFKC", content).splitlines(), 1)
            for name, pattern in rules.items() if pattern.search(line)]


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def audit(terms):
    rules = patterns(terms)
    hits = []
    files = 0

    def scan(label, data):
        for number, category in inspect(data, rules):
            hits.append((label, number, category))

    def fail(exc):
        raise exc

    for directory, folders, names in os.walk(ROOT, onerror=fail):
        if Path(directory) == ROOT:
            folders[:] = [f for f in folders if f != ".git"]
        for name in sorted(folders + names):
            path = Path(directory) / name
            relative = path.relative_to(ROOT).as_posix()
            scan("path", relative.encode())
            if path.is_symlink():
                hits.append(("path", 0, "symlink"))
            elif name in names:
                files += 1
                scan(f"worktree file {files}", path.read_bytes())

    # Check metadata as well as every historical patch across public refs, including deletions.
    log = git("log", "-p", "--branches", "--tags", "HEAD", "--format=fuller", "--no-color",
              "--no-ext-diff", "--no-textconv").decode("utf-8")
    safe_log = re.sub(r"^(Author|Commit): +" + re.escape(PUBLIC_IDENTITY) + r"$", "", log, flags=re.M)
    scan("git log", safe_log.encode())
    blobs = set()
    commits = git("rev-list", "--branches", "--tags", "HEAD").splitlines()
    for commit in commits:
        tree = git("ls-tree", "-rz", commit.decode()).split(b"\0")
        for entry in filter(None, tree):
            meta, name = entry.split(b"\t", 1)
            mode, kind, oid = meta.split()
            scan("history path", name)
            if mode not in (b"100644", b"100755") or kind != b"blob":
                hits.append(("history", 0, "unexpected object"))
            elif oid not in blobs:
                blobs.add(oid)
                scan("blob "+oid[:10].decode(), git("cat-file", "blob", oid.decode()))
    for label, line, category in hits:
        print(f"{label} line {line} [{category}]", file=sys.stderr)
    print(f"{files} working files, {len(commits)} commits, {len(blobs)} unique blobs, "
          f"{len(terms)} denylist terms, {len(hits)} hits")
    return int(bool(hits))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--denylist-file", help="External UTF-8 lines or - for stdin")
    args = parser.parse_args()
    terms = []
    if args.denylist_file:
        if args.denylist_file == "-":
            raw = sys.stdin.read()
        else:
            source = Path(args.denylist_file).resolve()
            if source.is_relative_to(ROOT):
                parser.error("Keep denylist data outside the repository")
            raw = source.read_text(encoding="utf-8-sig")
        terms = [term.strip() for term in raw.splitlines() if term.strip()]
        if not terms:
            parser.error("Empty denylist")
    raise SystemExit(audit(terms))
