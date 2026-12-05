# OpenWebText preparation

The nanoGPT experiment in Appendix C.5 expects `train.bin` and `val.bin` containing contiguous `uint16` GPT-2 token IDs. From the repository root:

```bash
python data/prepare_openwebtext.py --dry-run
python data/prepare_openwebtext.py
```

The default output is `data/openwebtext/`. Preparation downloads [OpenWebText](https://huggingface.co/datasets/Skylion007/openwebtext) at revision `79d93d786212f7344586290adb811d4ae6a1762c`, configuration `plain_text`. The [standard nanoGPT recipe](https://github.com/karpathy/nanoGPT/blob/master/data/openwebtext/prepare.py) splits documents with validation fraction 0.0005, seed 2357, and shuffling enabled; applies GPT-2 `encode_ordinary`; appends EOT token 50256 to each document; and concatenates tokens in contiguous shard order. Use the versions pinned in the root requirements. Allow substantial disk space for the source corpus, datasets cache, tokenization cache, and output binaries.

`metadata.json` records the resolved dataset revision, split settings, tokenizer and package versions, token counts, document order, and SHA-256 hashes of both binaries. The script fixes the data distribution and preparation recipe for new runs; it does not require original binary files. Change the destination with `--output-dir PATH`, or parallel tokenization with `--workers N`. Existing outputs require `--overwrite`.

A small preparation check exercises the same split, tokenization, and binary-writing functions without downloading the corpus:

```bash
python data/prepare_openwebtext.py --smoke --output-dir results/openwebtext_smoke
```

This uses twelve generated documents, a 25% validation split, and one worker. GPT-2 tokenizer files may download on first use. To test local documents, supply a JSONL file whose lines each contain a string `text` field:

```bash
python data/prepare_openwebtext.py --input-jsonl documents.jsonl --validation-fraction 0.25 --workers 1 --output-dir results/local_tokens
```

The repository contains preparation code, not the corpus. Source attribution and licensing are in [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).
