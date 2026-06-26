"""
upload_to_huggingface.py

Uploads model checkpoints and training data to Hugging Face.

Usage (run AFTER `huggingface-cli login`):

    # Upload checkpoints to model repo
    python upload_to_huggingface.py --what checkpoints

    # Upload training data to dataset repo
    python upload_to_huggingface.py --what data

    # Upload both
    python upload_to_huggingface.py --what all

The HF_USERNAME env var overrides the default username.
"""

import os
import sys
import argparse
from pathlib import Path
from huggingface_hub import HfApi, create_repo, upload_file, upload_folder

# ── Configuration ─────────────────────────────────────────────────────────────
HF_USERNAME      = os.environ.get('HF_USERNAME', 'SarahDaakour')
MODEL_REPO_ID    = f'{HF_USERNAME}/dark-whiteGPLM'
DATASET_REPO_ID  = f'{HF_USERNAME}/dark-whiteGPLM-data'

ROOT = Path(__file__).parent

CHECKPOINTS = {
    'white/ckpt.pt':         ROOT / 'out_white_random_control/ckpt.pt',
    'algae/ckpt.pt':         ROOT / 'out_algae/ckpt.pt',
    'dark/ckpt.pt':          ROOT / 'out_dark_random_control/ckpt.pt',
    'random_algae/ckpt.pt':  ROOT / 'out_random_algae_biased/ckpt.pt',
    'random_full/ckpt.pt':   ROOT / 'out_random_full/ckpt.pt',
}

DATA_FILES = {
    # Source sequences
    'char_white/input.txt':              ROOT / 'data/char_white/input.txt',
    'char_algae/input.txt':              ROOT / 'data/char_algae/input.txt',
    'char_dark/input.txt':               ROOT / 'data/char_dark/input.txt',
    'char_random_algae_biased/input.txt':ROOT / 'data/char_random_algae_biased/input.txt',
    'char_random_full/input.txt':        ROOT / 'data/char_random_full/input.txt',
    # Tokenised splits
    'char_white/train.bin':              ROOT / 'data/char_white/train.bin',
    'char_white/val.bin':                ROOT / 'data/char_white/val.bin',
    'char_algae/train.bin':              ROOT / 'data/char_algae/train.bin',
    'char_algae/val.bin':                ROOT / 'data/char_algae/val.bin',
    'char_dark/train.bin':               ROOT / 'data/char_dark/train.bin',
    'char_dark/val.bin':                 ROOT / 'data/char_dark/val.bin',
    'char_random_algae_biased/train.bin':ROOT / 'data/char_random_algae_biased/train.bin',
    'char_random_algae_biased/val.bin':  ROOT / 'data/char_random_algae_biased/val.bin',
    'char_random_full/train.bin':        ROOT / 'data/char_random_full/train.bin',
    'char_random_full/val.bin':          ROOT / 'data/char_random_full/val.bin',
    # Algae source FASTA (from Desktop, if present)
    'char_algae/algae_sampled_400k.fasta': Path(
        '/home/sd145/Desktop/dark_proteome/data_dark_proteome/char_algae/algae_sampled_400k.fasta'),
    # Prompts file
    'prompts_1000algae.csv':             ROOT / 'prompts_1000algae.csv',
}


def human_size(path):
    return f'{Path(path).stat().st_size / 1e6:.0f} MB'


def upload_checkpoints(api):
    print(f'\n── Creating / verifying model repo: {MODEL_REPO_ID} ──')
    create_repo(MODEL_REPO_ID, repo_type='model', exist_ok=True)

    # Upload README from CHECKPOINTS.md
    readme_src = ROOT / 'CHECKPOINTS.md'
    if readme_src.exists():
        print('  Uploading README (CHECKPOINTS.md) …')
        upload_file(
            path_or_fileobj=str(readme_src),
            path_in_repo='README.md',
            repo_id=MODEL_REPO_ID,
            repo_type='model',
            commit_message='Add README',
        )

    for repo_path, local_path in CHECKPOINTS.items():
        if not local_path.exists():
            print(f'  SKIP (not found): {local_path}')
            continue
        print(f'  Uploading {repo_path}  ({human_size(local_path)}) …')
        upload_file(
            path_or_fileobj=str(local_path),
            path_in_repo=repo_path,
            repo_id=MODEL_REPO_ID,
            repo_type='model',
            commit_message=f'Add {repo_path}',
        )
    print(f'\nCheckpoints uploaded → https://huggingface.co/{MODEL_REPO_ID}')


def upload_data(api):
    print(f'\n── Creating / verifying dataset repo: {DATASET_REPO_ID} ──')
    create_repo(DATASET_REPO_ID, repo_type='dataset', exist_ok=True)

    # Upload a dataset README
    readme_text = f"""# dark-whiteGPLM Training Data

Character-level protein-sequence datasets used to train five GPT-2 Small models.
See the model repo at https://huggingface.co/{MODEL_REPO_ID} and the code at
https://github.com/{HF_USERNAME}/dark-whiteGPLM for full details.

## Contents

- `char_white/` — annotated proteins from photosynthetic organisms
- `char_algae/` — algal proteome (400 k sequence subsample)
- `char_dark/` — uncharacterised / "dark" proteins
- `char_random_algae_biased/` — composition-matched random sequences (algae frequencies)
- `char_random_full/` — max-entropy random sequences (uniform 20 AA)

Each directory contains `input.txt` (source sequences), `train.bin` and `val.bin`
(tokenised uint16 arrays, 90/10 split), and optionally the source FASTA.
"""
    import tempfile, os
    with tempfile.NamedTemporaryFile(mode='w', suffix='.md', delete=False) as fh:
        fh.write(readme_text)
        tmp_readme = fh.name
    upload_file(
        path_or_fileobj=tmp_readme,
        path_in_repo='README.md',
        repo_id=DATASET_REPO_ID,
        repo_type='dataset',
        commit_message='Add README',
    )
    os.unlink(tmp_readme)

    for repo_path, local_path in DATA_FILES.items():
        if not local_path.exists():
            print(f'  SKIP (not found): {local_path}')
            continue
        print(f'  Uploading {repo_path}  ({human_size(local_path)}) …')
        upload_file(
            path_or_fileobj=str(local_path),
            path_in_repo=repo_path,
            repo_id=DATASET_REPO_ID,
            repo_type='dataset',
            commit_message=f'Add {repo_path}',
        )
    print(f'\nData uploaded → https://huggingface.co/datasets/{DATASET_REPO_ID}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--what', choices=['checkpoints', 'data', 'all'],
                        default='all', help='What to upload')
    parser.add_argument('--username', default=None,
                        help='Override HF username')
    args = parser.parse_args()

    global HF_USERNAME, MODEL_REPO_ID, DATASET_REPO_ID
    if args.username:
        HF_USERNAME    = args.username
        MODEL_REPO_ID  = f'{HF_USERNAME}/dark-whiteGPLM'
        DATASET_REPO_ID = f'{HF_USERNAME}/dark-whiteGPLM-data'

    api = HfApi()
    try:
        whoami = api.whoami()
        print(f'Logged in as: {whoami["name"]}')
    except Exception:
        print('ERROR: Not logged in to Hugging Face.')
        print('Run:  huggingface-cli login')
        sys.exit(1)

    if args.what in ('checkpoints', 'all'):
        upload_checkpoints(api)
    if args.what in ('data', 'all'):
        upload_data(api)


if __name__ == '__main__':
    main()
