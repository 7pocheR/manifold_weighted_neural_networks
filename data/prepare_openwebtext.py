"""Prepare nanoGPT uint16 token streams using the standard OpenWebText recipe.

Adapted from karpathy/nanoGPT/data/openwebtext/prepare.py (MIT License,
Copyright (c) 2022 Andrej Karpathy); see THIRD_PARTY_NOTICES.md. The default
recipe uses a seeded 0.0005 validation split, GPT-2 encode_ordinary, and one
appended end-of-text token per document. Dataset distribution revision and
output checksums are recorded; this does not assert historical byte identity.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path

DEFAULT_DATASET = 'Skylion007/openwebtext'
DEFAULT_REVISION = '79d93d786212f7344586290adb811d4ae6a1762c'
ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    sha = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            sha.update(block)
    return sha.hexdigest()


def prepare(dataset, output_dir, *, validation_fraction, split_seed, encoding, workers):
    import numpy as np
    import tiktoken
    from tqdm import tqdm

    encoder = tiktoken.get_encoding(encoding)
    if encoder.max_token_value >= 2 ** 16:
        raise ValueError('Encoding token IDs do not fit in uint16')
    if len(dataset) < 2:
        raise ValueError('At least two documents are required')
    split = dataset.train_test_split(test_size=validation_fraction, seed=split_seed, shuffle=True)
    split['val'] = split.pop('test')

    def tokenize(example):
        ids = encoder.encode_ordinary(example['text'])
        ids.append(encoder.eot_token)
        return {'ids': ids, 'len': len(ids)}

    tokenized = split.map(tokenize, remove_columns=dataset.column_names,
                          desc='Tokenizing', num_proc=workers)
    outputs = {}
    for name, documents in tokenized.items():
        count = int(np.sum(documents['len'], dtype=np.uint64))
        path = output_dir / f'{name}.bin'
        array = np.memmap(path, dtype=np.uint16, mode='w+', shape=(count,))
        shards = min(1024, len(documents))
        offset = 0
        for index in tqdm(range(shards), desc=f'Writing {name}.bin'):
            batch = documents.shard(num_shards=shards, index=index, contiguous=True).with_format('numpy')
            tokens = np.concatenate(batch['ids'])
            array[offset:offset + len(tokens)] = tokens
            offset += len(tokens)
        assert offset == count
        array.flush()
        del array
        outputs[name] = {'file': path.name, 'documents': len(documents), 'tokens': count,
                         'bytes': path.stat().st_size, 'sha256': digest(path),
                         'split_fingerprint': split[name]._fingerprint}
    return {'encoding': encoding, 'eot_token': encoder.eot_token,
            'tokenization': 'encode_ordinary; append one EOT per document',
            'dtype': 'uint16', 'byte_order': __import__('sys').byteorder,
            'split_seed': split_seed, 'validation_fraction': validation_fraction,
            'shuffle': True, 'document_order': 'datasets train_test_split order; contiguous shard concatenation',
            'source_fingerprint': dataset._fingerprint, 'outputs': outputs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'data/openwebtext')
    parser.add_argument('--dataset', default=DEFAULT_DATASET)
    parser.add_argument('--config', default='plain_text')
    parser.add_argument('--revision', default=DEFAULT_REVISION)
    parser.add_argument('--validation-fraction', type=float, default=0.0005)
    parser.add_argument('--split-seed', type=int, default=2357)
    parser.add_argument('--encoding', choices=['gpt2'], default='gpt2')
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--input-jsonl', type=Path, help='Local JSONL documents with a text field; no corpus download')
    parser.add_argument('--smoke', action='store_true', help='Prepare twelve generated documents using a 25 percent validation split')
    parser.add_argument('--dry-run', action='store_true', help='Show settings without importing dependencies or accessing data')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    if args.workers < 1 or not 0 < args.validation_fraction < 1:
        parser.error('workers must be positive and validation-fraction must be between zero and one')
    if args.smoke and args.input_jsonl:
        parser.error('--smoke and --input-jsonl are mutually exclusive')
    if args.smoke:
        args.validation_fraction = 0.25
        args.workers = 1
    settings = vars(args).copy()
    settings = {key: str(value) if isinstance(value, Path) else value for key, value in settings.items()}
    if args.dry_run:
        print(json.dumps(settings, indent=2))
        return
    occupied = [name for name in ['train.bin', 'val.bin', 'metadata.json'] if (args.output_dir / name).exists()]
    if occupied and not args.overwrite:
        parser.error(f'Output files already exist: {occupied}; use --overwrite to replace them')
    from datasets import Dataset, load_dataset
    source = {}
    if args.smoke:
        dataset = Dataset.from_list([{'text': f'Synthetic document {i}. The matrix experiment uses explicit settings.'} for i in range(12)])
        source = {'kind': 'smoke', 'documents': 12}
    elif args.input_jsonl:
        records = [json.loads(line) for line in args.input_jsonl.read_text().splitlines() if line.strip()]
        if any(not isinstance(record.get('text'), str) for record in records):
            parser.error('Every JSONL record must have a string text field')
        dataset = Dataset.from_list([{'text': record['text']} for record in records])
        source = {'kind': 'local_jsonl', 'path': str(args.input_jsonl.resolve()), 'sha256': digest(args.input_jsonl)}
    else:
        from huggingface_hub import HfApi
        resolved_revision = HfApi().dataset_info(args.dataset, revision=args.revision).sha
        dataset = load_dataset(args.dataset, args.config, revision=resolved_revision, split='train', num_proc=args.workers)
        source = {'kind': 'huggingface', 'dataset': args.dataset, 'config': args.config,
                  'requested_revision': args.revision, 'resolved_revision': resolved_revision}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metadata = prepare(dataset, args.output_dir, validation_fraction=args.validation_fraction,
                       split_seed=args.split_seed, encoding=args.encoding, workers=args.workers)
    metadata.update(source=source, command_settings=settings, preparation_script_sha256=digest(__file__),
                    versions={name: importlib.metadata.version(name) for name in ['numpy', 'datasets', 'tiktoken', 'huggingface-hub', 'pyarrow']})
    (args.output_dir / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(json.dumps(metadata['outputs'], indent=2))
    print(f'Wrote {args.output_dir / "metadata.json"}')


if __name__ == '__main__':
    main()
