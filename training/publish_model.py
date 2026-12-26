"""Upload the merged model to Hugging Face, where Skynet.app downloads it from. Needs `hf auth login` (write token).

  python training/publish_model.py             uploads to a private repository; run it again to continue after an error
  python training/publish_model.py --public    the same, then makes it public: the app can download only a public model
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assistant"))
from model_files import PROJECT, REPO, REVISION, complete

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", type=Path, default=PROJECT / "decision_model_mlx")
    p.add_argument("--public", action="store_true")
    a = p.parse_args()
    folder = a.model.resolve()
    if not complete(folder):
        sys.exit(f"ERROR: no complete model in {folder}")
    from huggingface_hub import HfApi
    api = HfApi()
    api.create_repo(REPO, private=True, exist_ok=True)
    api.upload_file(path_or_fileobj=Path(__file__).with_name("model_card.md"), path_in_repo="README.md", repo_id=REPO)
    if any(t.name == REVISION for t in api.list_repo_refs(REPO).tags):
        sys.exit(f"ERROR: {REVISION} is already published. Set a new REVISION in model_files.py for a new model.")
    done = api.upload_folder(folder_path=folder, repo_id=REPO, ignore_patterns=["README.md", ".*"])
    api.create_tag(REPO, tag=REVISION, revision=done.oid)      # the app downloads this tag
    if a.public:
        api.update_repo_settings(REPO, private=False)
    print(f"https://huggingface.co/{REPO} ({'private' if api.model_info(REPO).private else 'public'})")
