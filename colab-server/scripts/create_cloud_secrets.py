"""Run manually in Cloud Shell after choosing a billed Google Cloud project."""
import argparse
from getpass import getpass
import shutil
import subprocess


def main() -> None:
    parser = argparse.ArgumentParser(description="Create two NEW Secret Manager secrets using hidden input")
    parser.add_argument("--project", required=True)
    args = parser.parse_args()
    gcloud = shutil.which("gcloud")
    if not gcloud:
        raise SystemExit("gcloud is missing. Run this script in Google Cloud Shell.")
    app_token = getpass("App access token (32+ characters; save in your password manager): ").strip()
    model_token = getpass("Model-only token (a different 32+ character value): ").strip()
    if min(len(app_token), len(model_token)) < 32 or app_token == model_token:
        raise SystemExit("Tokens must be different and at least 32 characters long. No secrets created.")
    for name, value in [("upsist-app-token", app_token), ("upsist-model-token", model_token)]:
        # No token in argv, logs, files or shell history. Existing secrets are never overwritten.
        completed = subprocess.run(
            [gcloud, "secrets", "create", name, "--project", args.project,
             "--replication-policy=automatic", "--data-file=-"],
            input=value.encode("utf-8"), check=False,
        )
        if completed.returncode:
            raise SystemExit(f"Stopped at {name}. Any earlier successfully created secret is preserved. "
                             "Inspect Secret Manager before rerunning; existing secrets are not overwritten.")
    print("Two secrets created. Store the MODEL token in Colab Secrets as UPSIST_MODEL_TOKEN.")
    print("Use only the APP token in Flutter. Neither token has been printed.")


if __name__ == "__main__":
    main()
