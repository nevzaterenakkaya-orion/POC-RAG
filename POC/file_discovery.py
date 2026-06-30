from pathlib import Path
from github import Github
from urllib.parse import urlparse

SUPPORTED_EXTENSIONS = {
    ".py",
    ".js",
    ".ts",
    ".go",
    ".java",
    ".cs"
}

def discover_files(repo_dir):

    files = []

    for file in Path(repo_dir).rglob("*"):

        if file.suffix in SUPPORTED_EXTENSIONS:
            files.append(str(file))

    return files

def read_dependencies(repo_dir):

    req = Path(repo_dir) / "requirements.txt"

    if req.exists():

        return req.read_text()

def parse_repo(repo_url):
    if repo_url.startswith("http"):

        path = urlparse(repo_url).path.strip("/")
        parts = path.split("/")

        if len(parts) < 2:
            raise ValueError("Invalid GitHub URL")

        return f"{parts[-2]}/{parts[-1]}"

    return repo_url


def discover_w_api(repo_url, token=None):

    g = Github(token) if token else Github()

    repo_name = parse_repo(repo_url)
    print(repo_name)
    repo = g.get_repo(repo_name)

    files = {}

    tree = repo.get_git_tree(
        repo.default_branch,
        recursive=True
    )

    for item in tree.tree:

        if item.type != "blob":
            continue

        try:

            content = repo.get_contents(item.path)

            files[item.path] = (
                content.decoded_content
                .decode("utf-8", errors="ignore")
            )

        except Exception as e:

            print(
                f"Failed to load {item.path}: {e}"
            )

    return files