param(
    [string]$CommitMessage = ""
)

$ErrorActionPreference = "Stop"

# Run from anywhere: Git resolves the repository root from this script's location.
$repoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -LiteralPath $repoRoot

if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    throw "Git was not found on PATH. Install Git or run this from Git Bash/PowerShell with Git available."
}

$branch = git branch --show-current
if ($LASTEXITCODE -ne 0 -or -not $branch) {
    throw "Could not determine the current Git branch. Make sure this folder is a Git repository and has a checked-out branch."
}

$remote = git remote get-url origin 2>$null
if ($LASTEXITCODE -ne 0 -or -not $remote) {
    throw "No 'origin' remote is configured. Add your GitHub remote with: git remote add origin <repository-url>"
}

# Pathspec excludes anything except Python source files, including deletions of .py files.
git add -A -- '*.py'
if ($LASTEXITCODE -ne 0) {
    throw "Could not stage Python files."
}

git diff --cached --quiet
if ($LASTEXITCODE -eq 0) {
    Write-Host "No Python changes to commit."
    exit 0
}
if ($LASTEXITCODE -ne 1) {
    throw "Could not inspect staged changes."
}

if ([string]::IsNullOrWhiteSpace($CommitMessage)) {
    $CommitMessage = "Update Python code $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
}

git commit -m $CommitMessage
if ($LASTEXITCODE -ne 0) {
    throw "Git commit failed. Review the message above and resolve any Git identity or hook issues."
}

# Incorporate remote commits without rewriting the remote branch. If conflicts occur,
# leave the rebase in place so the user can resolve them with Git's normal workflow.
git fetch origin $branch
if ($LASTEXITCODE -ne 0) {
    throw "Fetch failed. Check your network connection and GitHub authentication. Your local commit is preserved."
}

git rebase "origin/$branch"
if ($LASTEXITCODE -ne 0) {
    throw "Rebase stopped, likely due to conflicts. Resolve them, run 'git rebase --continue', then run this script again. Your commit is preserved."
}

git push -u origin $branch
if ($LASTEXITCODE -ne 0) {
    throw "Push failed. Check your GitHub authentication and network connection. Your local commit is preserved."
}

Write-Host "Pushed Python changes to origin/$branch."
