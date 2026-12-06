"""Download the released PushT archive using Hugging Face's standard client."""

import argparse
from huggingface_hub import hf_hub_download


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--repository", default="quentinll/lewm-pusht")
    parser.add_argument("--filename", default="pusht_expert_train.h5.zst")
    args = parser.parse_args()
    print(
        hf_hub_download(
            args.repository, args.filename, repo_type="dataset", local_dir=args.output
        )
    )


if __name__ == "__main__":
    main()
