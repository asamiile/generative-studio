"""Merge safe Dependabot PRs, publish the release, and report to Discord.

Anything this script cannot prove safe is left open and listed in the report.
"""

import json
import os
import re
import subprocess
import time
import urllib.request

REPO = os.environ["GITHUB_REPOSITORY"]
DRY_RUN = os.environ.get("DRY_RUN") != "false"
WEBHOOK_URL = os.environ.get("DISCORD_WEBHOOK_URL", "")

BASE = "main"
CI_WORKFLOW = "ci.yml"
CI_WORKFLOW_NAME = "CI"
RELEASE_WORKFLOW = "release.yml"
RELEASE_BRANCH = "release-please--branches--main"
RELEASE_FILES = {".release-please-manifest.json", "CHANGELOG.md"}
RUN_TIMEOUT_SECONDS = 20 * 60
POLL_SECONDS = 10

PR_FIELDS = (
    "number,title,url,author,headRefName,headRefOid,isDraft,isCrossRepository,"
    "mergeable,statusCheckRollup,commits,files"
)


class StepFailed(Exception):
    pass


def gh(*args):
    result = subprocess.run(["gh", *args], capture_output=True, text=True)
    if result.returncode != 0:
        raise StepFailed(f"gh {' '.join(args[:3])}: {result.stderr.strip()[:300]}")
    return result.stdout


def view_pr(number):
    # GitHub computes mergeability lazily, so the first read is often UNKNOWN.
    for _ in range(6):
        pr = json.loads(gh("pr", "view", str(number), "-R", REPO, "--json", PR_FIELDS))
        if pr["mergeable"] != "UNKNOWN":
            break
        time.sleep(5)
    return pr


def requirement_versions(diff, sign):
    pattern = rf"^{re.escape(sign)}([A-Za-z0-9._-]+)(?:\[[^\]]*\])?\s*[>=~]=\s*([0-9][^\s,;]*)"
    return {name.lower(): version for name, version in re.findall(pattern, diff, re.M)}


def version_problem(pr):
    """Return why the version bumps need a human, or None if all are minor/patch."""
    message = "\n".join(commit["messageBody"] for commit in pr["commits"])
    _, _, metadata = message.partition("updated-dependencies:")
    dependencies = re.split(r"^- dependency-name: ", metadata, flags=re.M)[1:]
    if not dependencies:
        return "update type unknown"

    old = new = None
    for block in dependencies:
        name = block.splitlines()[0].strip().strip("\"'")
        update_type = re.search(r"update-type: version-update:semver-(\w+)", block)
        if update_type:
            if update_type.group(1) not in ("minor", "patch"):
                return f"major update ({name})"
            continue
        # Dependabot omits update-type for `>=` requirements, so compare the diff.
        if old is None:
            diff = gh("pr", "diff", str(pr["number"]), "-R", REPO)
            old, new = requirement_versions(diff, "-"), requirement_versions(diff, "+")
        before, after = old.get(name.lower()), new.get(name.lower())
        if not before or not after:
            return f"update type unknown ({name})"
        if before.split(".")[0] != after.split(".")[0]:
            return f"major update ({name})"
    return None


def checks_problem(pr):
    checks = pr["statusCheckRollup"] or []
    if not any(check.get("workflowName") == CI_WORKFLOW_NAME for check in checks):
        return "CI has not run"
    for check in checks:
        state = check.get("conclusion") or check.get("state") or "PENDING"
        if state not in ("SUCCESS", "NEUTRAL", "SKIPPED"):
            name = check.get("name") or check.get("context")
            return f"check not green ({name}: {state.lower()})"
    return None


def manual_reason(pr):
    if pr["author"]["login"] != "app/dependabot" or pr["isCrossRepository"]:
        return "not a Dependabot PR"
    if pr["isDraft"]:
        return "draft"
    authors = {a["login"] for commit in pr["commits"] for a in commit["authors"]}
    if authors != {"dependabot[bot]"}:
        return "contains commits not made by Dependabot"
    # GITHUB_TOKEN is not allowed to merge changes to workflow files.
    if any(f["path"].startswith(".github/workflows/") for f in pr["files"]):
        return "changes workflow files"
    problems = [version_problem(pr), checks_problem(pr)]
    if pr["mergeable"] != "MERGEABLE":
        problems.append(f"not mergeable ({pr['mergeable'].lower()})")
    return ", ".join(p for p in problems if p) or None


def is_release_pr(pr):
    return (
        pr["author"]["login"] == "app/github-actions"
        and pr["headRefName"] == RELEASE_BRANCH
        and not pr["isCrossRepository"]
    )


def merge(pr):
    # The explicit subject keeps the prefix release-please reads, and pinning the
    # head commit refuses anything pushed after the checks above.
    gh(
        "pr", "merge", str(pr["number"]), "-R", REPO, "--squash",
        "--match-head-commit", pr["headRefOid"],
        "--subject", f"{pr['title']} (#{pr['number']})", "--body", "",
    )


def dispatched_runs(workflow):
    return json.loads(gh(
        "run", "list", "-R", REPO, "--workflow", workflow, "--branch", BASE,
        "--event", "workflow_dispatch", "--limit", "20",
        "--json", "databaseId,status,conclusion,url,headSha",
    ))


def run_workflow(workflow):
    """Dispatch a workflow on BASE, wait for it, and return the commit it ran on.

    Merges made with GITHUB_TOKEN do not trigger push workflows; dispatches do run.
    """
    known = {run["databaseId"] for run in dispatched_runs(workflow)}
    gh("workflow", "run", workflow, "-R", REPO, "--ref", BASE)
    deadline = time.monotonic() + RUN_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        time.sleep(POLL_SECONDS)
        run = next((r for r in dispatched_runs(workflow) if r["databaseId"] not in known), None)
        if run and run["status"] == "completed":
            if run["conclusion"] != "success":
                raise StepFailed(f"{workflow} on {BASE}: {run['conclusion']} {run['url']}")
            return run["headSha"]
    raise StepFailed(f"{workflow} on {BASE}: timed out")


def open_prs():
    listed = json.loads(gh(
        "pr", "list", "-R", REPO, "--state", "open", "--base", BASE,
        "--limit", "100", "--json", "number",
    ))
    return [view_pr(pr["number"]) for pr in sorted(listed, key=lambda pr: pr["number"])]


def latest_tag():
    tags = json.loads(gh("release", "list", "-R", REPO, "--limit", "1", "--json", "tagName"))
    return tags[0]["tagName"] if tags else None


def publish_release():
    tested_commit = run_workflow(CI_WORKFLOW)
    run_workflow(RELEASE_WORKFLOW)
    release_pr = next((pr for pr in open_prs() if is_release_pr(pr)), None)
    if not release_pr:
        return "nothing to release"
    unexpected = {f["path"] for f in release_pr["files"]} - RELEASE_FILES
    if unexpected:
        raise StepFailed(f"release PR changes unexpected files: {', '.join(sorted(unexpected))}")
    head = json.loads(gh("api", f"repos/{REPO}/commits/{BASE}"))["sha"]
    if head != tested_commit:
        raise StepFailed(f"{BASE} moved while releasing; run this workflow again")
    previous = latest_tag()
    merge(release_pr)
    run_workflow(RELEASE_WORKFLOW)
    tag = latest_tag()
    if tag == previous:
        raise StepFailed("release PR was merged but no GitHub Release was created")
    return f"published {tag} https://github.com/{REPO}/releases/tag/{tag}"


def pr_line(pr, note=""):
    return f"- [#{pr['number']}](<{pr['url']}>) {pr['title']}{note}"


def build_report(merged, manual, release, errors):
    title = f"**{REPO} monthly update**" + (" (dry run, nothing changed)" if DRY_RUN else "")
    lines = [title]
    # Listed first so that truncating a long report never hides a failure.
    if errors:
        lines.append("Failed:")
        lines += [f"- {error}" for error in errors]
    lines.append(f"{'Would merge' if DRY_RUN else 'Merged'}: {len(merged)}")
    lines += [pr_line(pr) for pr in merged]
    lines.append(f"Release: {release}")
    lines.append(f"Needs manual review: {len(manual)}")
    lines += [pr_line(pr, f" - {reason}") for pr, reason in manual]
    return "\n".join(lines)


def notify(report):
    print(report)
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(summary, "a") as f:
            f.write(report.replace("\n", "\n\n") + "\n")
    if not WEBHOOK_URL:
        print("::warning::DISCORD_WEBHOOK_URL is not set; skipped the Discord notification")
        return
    run_url = f"https://github.com/{REPO}/actions/runs/{os.environ.get('GITHUB_RUN_ID', '')}"
    # Discord rejects messages over 2000 characters.
    content = report if len(report) <= 1800 else report[:1800].rsplit("\n", 1)[0] + "\n..."
    body = {"content": f"{content}\nDetails: <{run_url}>", "allowed_mentions": {"parse": []}}
    request = urllib.request.Request(
        WEBHOOK_URL,
        data=json.dumps(body).encode(),
        # Discord blocks urllib's default User-Agent.
        headers={"Content-Type": "application/json", "User-Agent": "monthly-release"},
    )
    try:
        urllib.request.urlopen(request, timeout=30).close()
    except (OSError, ValueError) as error:
        # The exception text can contain the webhook URL, which is a secret.
        raise SystemExit(f"Discord notification failed: {type(error).__name__}") from None


def main():
    merged, manual, errors = [], [], []
    release = "not attempted"
    try:
        prs = open_prs()
        release_pr = next((pr for pr in prs if is_release_pr(pr)), None)
        for pr in prs:
            if pr is release_pr:
                continue
            if reason := manual_reason(pr):
                manual.append((pr, reason))
                continue
            if not DRY_RUN:
                try:
                    if merged:
                        # An earlier merge in this run may have caused a conflict.
                        pr = view_pr(pr["number"])
                        if reason := manual_reason(pr):
                            manual.append((pr, reason))
                            continue
                    merge(pr)
                except StepFailed as error:
                    manual.append((pr, "merge failed"))
                    errors.append(str(error))
                    continue
            merged.append(pr)

        if not merged and not release_pr:
            release = "nothing to release"
        elif DRY_RUN:
            release = "would run CI on main, then publish"
            if release_pr:
                release += f" (open release PR: {release_pr['title']})"
        else:
            release = "stopped"
            release = publish_release()
    except StepFailed as error:
        errors.append(str(error))
    except Exception as error:
        errors.append(f"unexpected error: {type(error).__name__}")
        raise
    finally:
        notify(build_report(merged, manual, release, errors))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
