from __future__ import annotations

import collections
import math
import textwrap
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from PIL import Image

from data.flickr_dataset import FlickrDataset
from data.image.transforms import get_val_transforms
from data.image.image_utils import load_image
from data.text.vocabulary import clean_caption, tokenize
from evaluate import _get_ngrams, _lcs_length, _UniqueImageDataset
from utils import logger_setup


def _sentence_bleu4(refs, hyp):
    if not hyp:
        return 0.0
    log_bp = min(0.0, 1.0 - sum(len(r) for r in refs) / (len(refs) * max(len(hyp), 1)))
    log_score = 0.0
    for n in range(1, 5):
        hyp_ng = _get_ngrams(hyp, n)
        clipped = sum(
            min(cnt, max(_get_ngrams(r, n).get(ng, 0) for r in refs))
            for ng, cnt in hyp_ng.items() if len(ng) == n
        )
        total = max(len(hyp) - n + 1, 0)
        if total == 0 or clipped == 0:
            return 0.0
        log_score += math.log(clipped / total)
    return math.exp(log_bp + log_score / 4)


def _rouge_l_f1(refs, hyp):
    best = 0.0
    for ref in refs:
        if not hyp or not ref:
            continue
        lcs = _lcs_length(ref, hyp)
        p, r = lcs / len(hyp), lcs / len(ref)
        if p + r > 0:
            best = max(best, 2 * p * r / (p + r))
    return best


def _build_df(all_refs_flat, max_n=4):
    df: dict[tuple, int] = collections.defaultdict(int)
    for ref in all_refs_flat:
        seen: set[tuple] = set()
        for ng in _get_ngrams(ref, max_n):
            if ng not in seen:
                df[ng] += 1
                seen.add(ng)
    return df


def _per_image_cider(refs, hyp, df, num_refs, max_n=4):
    def tfidf(ngrams):
        return {ng: cnt * math.log((num_refs + 1.0) / (df.get(ng, 0) + 1.0))
                for ng, cnt in ngrams.items()}
    def norm(v):
        return math.sqrt(sum(x * x for x in v.values()))
    hyp_w = tfidf(_get_ngrams(hyp, max_n))
    scores = []
    for n in range(1, max_n + 1):
        hyp_n = {k: v for k, v in hyp_w.items() if len(k) == n}
        hn = norm(hyp_n)
        ref_sum = 0.0
        for ref in refs:
            ref_n = {k: v for k, v in tfidf(_get_ngrams(ref, n)).items() if len(k) == n}
            rn = norm(ref_n)
            if hn == 0 or rn == 0:
                continue
            ref_sum += sum(hyp_n.get(ng, 0.0) * w for ng, w in ref_n.items()) / (hn * rn)
        scores.append((10.0 / len(refs)) * ref_sum)
    return sum(scores) / max_n if scores else 0.0


def load_test_data(data_root: Path, seed: int = 42):
    transform = get_val_transforms(image_size=224)
    _, _, test_ds = FlickrDataset.create_splits(
        root_dir=data_root, seed=seed, test_transform=transform,
    )
    image_to_refs: dict[str, list[list[str]]] = collections.defaultdict(list)
    for fname, caption in test_ds.samples:
        image_to_refs[fname].append(tokenize(clean_caption(caption)))
    unique_fnames = list(image_to_refs.keys())
    return transform, image_to_refs, unique_fnames


def run_inference(gen, unique_fnames, image_to_refs, data_root, transform,
                  batch_size, max_len, device, label):
    infer_ds = _UniqueImageDataset(data_root / "Images", unique_fnames, transform)
    loader = DataLoader(infer_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    hyp_map: dict[str, list[str]] = {}
    gen.model.eval()
    for images, fnames in tqdm(loader, desc=f"[{label}] inference"):
        captions = gen.generate_caption(images.to(device), max_len=max_len, skip_special=True)
        for fname, cap in zip(fnames, captions):
            hyp_map[fname] = tokenize(clean_caption(cap))
    return hyp_map


def analyze_failures(
    vit_hyp: dict[str, list[str]],
    cnn_hyp: dict[str, list[str]],
    image_to_refs: dict[str, list[list[str]]],
    unique_fnames: list[str],
    data_root: Path,
    out_dir: Path,
    bottom_pct: float = 0.10,
):
    out_dir.mkdir(parents=True, exist_ok=True)

    all_refs_flat = [r for refs in image_to_refs.values() for r in refs]
    df = _build_df(all_refs_flat)
    num_refs = len(all_refs_flat)

    vit_cider, cnn_cider = [], []
    for fname in unique_fnames:
        refs = image_to_refs[fname]
        vit_cider.append(_per_image_cider(refs, vit_hyp[fname], df, num_refs))
        cnn_cider.append(_per_image_cider(refs, cnn_hyp[fname], df, num_refs))

    vit_arr = np.array(vit_cider)
    cnn_arr = np.array(cnn_cider)
    n_bottom = max(1, int(len(unique_fnames) * bottom_pct))

    vit_bottom_idx = np.argsort(vit_arr)[:n_bottom]
    cnn_bottom_idx = np.argsort(cnn_arr)[:n_bottom]

    def _write_failures(model_name, bottom_idx, hyp_map, scores, out_path):
        lines = []
        lines.append(f"{'='*80}")
        lines.append(f"  FAILURE MODES: {model_name}  (bottom {bottom_pct*100:.0f}%, n={n_bottom})")
        lines.append(f"{'='*80}\n")
        for rank, idx in enumerate(bottom_idx, 1):
            fname = unique_fnames[idx]
            refs = image_to_refs[fname]
            hyp = hyp_map[fname]
            score = scores[idx]

            # Simple failure categorisation
            ref_words = set(w for r in refs for w in r)
            hyp_set = set(hyp)
            overlap_frac = len(hyp_set & ref_words) / max(len(hyp_set), 1)
            if len(hyp) == 0:
                category = "EMPTY OUTPUT"
            elif overlap_frac < 0.20:
                category = "WRONG SCENE  (low word overlap)"
            elif len(hyp) <= 4:
                category = "TRUNCATED    (very short output)"
            else:
                category = "PARTIAL MATCH(some overlap)"

            lines.append(f"Rank {rank:>3} | CIDEr={score:.4f} | {category}")
            lines.append(f"  File: {fname}")
            lines.append(f"  Generated : {' '.join(hyp) or '<empty>'}")
            for i, ref in enumerate(refs[:3], 1):   # show up to 3 refs
                lines.append(f"  Reference {i}: {' '.join(ref)}")
            lines.append(f"  Word overlap: {overlap_frac:.1%}  "
                         f"| Hyp len: {len(hyp)}  "
                         f"| Mean ref len: {np.mean([len(r) for r in refs]):.1f}")

            # hallucinated words in this image
            hallucinated = sorted(hyp_set - ref_words)
            if hallucinated:
                lines.append(f"  Hallucinated words: {', '.join(hallucinated[:10])}")
            lines.append("")

        # Aggregate failure category counts
        cats: dict[str, int] = collections.Counter()
        for idx in bottom_idx:
            fname = unique_fnames[idx]
            refs = image_to_refs[fname]
            hyp = hyp_map[fname]
            ref_words = set(w for r in refs for w in r)
            hyp_set = set(hyp)
            overlap_frac = len(hyp_set & ref_words) / max(len(hyp_set), 1)
            if len(hyp) == 0:
                cats["EMPTY OUTPUT"] += 1
            elif overlap_frac < 0.20:
                cats["WRONG SCENE"] += 1
            elif len(hyp) <= 4:
                cats["TRUNCATED"] += 1
            else:
                cats["PARTIAL MATCH"] += 1

        lines.append(f"\n{'='*40}")
        lines.append("  Category sumary")
        lines.append(f"{'='*40}")
        for cat, cnt in sorted(cats.items(), key=lambda x: -x[1]):
            lines.append(f"  {cat:<30} {cnt:>4} ({cnt/n_bottom:.0%})")

        out_path.write_text("\n".join(lines))
        print(f"  Saved → {out_path}")

    vit_path = out_dir / "failure_modes_vit.txt"
    cnn_path = out_dir / "failure_modes_cnn.txt"
    _write_failures("ViT", vit_bottom_idx, vit_hyp, vit_arr, vit_path)
    _write_failures("CNN", cnn_bottom_idx, cnn_hyp, cnn_arr, cnn_path)

    # Shared worst
    combined = vit_arr + cnn_arr
    shared_bottom = np.argsort(combined)[:n_bottom]
    shared_path = out_dir / "failure_modes_shared.txt"
    lines = [f"{'='*80}", "  IMAGES THAT ARE HARD FOR BOTH MODELS", f"{'='*80}\n"]
    for rank, idx in enumerate(shared_bottom, 1):
        fname = unique_fnames[idx]
        refs = image_to_refs[fname]
        lines.append(
            f"Rank {rank:>3} | CIDEr ViT={vit_arr[idx]:.4f}  CNN={cnn_arr[idx]:.4f}"
        )
        lines.append(f"  File: {fname}")
        lines.append(f"  ViT: {' '.join(vit_hyp[fname]) or '<empty>'}")
        lines.append(f"  CNN: {' '.join(cnn_hyp[fname]) or '<empty>'}")
        lines.append(f"  Ref: {' '.join(refs[0])}")
        lines.append("")
    shared_path.write_text("\n".join(lines))
    print(f"  Saved → {shared_path}")

    print(f"\n  ViT  mean CIDEr (bottom {bottom_pct:.0%}): {vit_arr[vit_bottom_idx].mean():.4f}  "
          f"(overall {vit_arr.mean():.4f})")
    print(f"  CNN  mean CIDEr (bottom {bottom_pct:.0%}): {cnn_arr[cnn_bottom_idx].mean():.4f}  "
          f"(overall {cnn_arr.mean():.4f})")


def analyze_vocab(
    vit_hyp: dict[str, list[str]],
    cnn_hyp: dict[str, list[str]],
    image_to_refs: dict[str, list[list[str]]],
    unique_fnames: list[str],
    out_dir: Path,
    top_n: int = 30,
):
    out_dir.mkdir(parents=True, exist_ok=True)

    def _stats(hyp_map, name):
        all_tokens: list[str] = []
        hallucinated_counter: dict[str, int] = collections.Counter()
        missed_counter: dict[str, int] = collections.Counter()
        per_image_hall_rate: list[float] = []
        ttr_list: list[float] = []

        for fname in unique_fnames:
            hyp = hyp_map[fname]
            refs = image_to_refs[fname]
            ref_words = set(w for r in refs for w in r)
            hyp_set = set(hyp)

            all_tokens.extend(hyp)

            # Hallucinated: in hyp but not in any reference
            for w in hyp_set:
                if w not in ref_words:
                    hallucinated_counter[w] += 1
            per_image_hall_rate.append(
                len(hyp_set - ref_words) / max(len(hyp_set), 1)
            )

            # Missed: in references but never in hyp
            for w in ref_words:
                if w not in hyp_set:
                    missed_counter[w] += 1

            # Type-token ratio
            if hyp:
                ttr_list.append(len(set(hyp)) / len(hyp))

        vocab_size = len(set(all_tokens))
        mean_ttr = np.mean(ttr_list)
        mean_hall_rate = np.mean(per_image_hall_rate)
        total_tokens = len(all_tokens)

        return {
            "name": name,
            "vocab_size": vocab_size,
            "total_tokens": total_tokens,
            "mean_ttr": mean_ttr,
            "mean_hallucination_rate": mean_hall_rate,
            "top_hallucinated": hallucinated_counter.most_common(top_n),
            "top_missed": missed_counter.most_common(top_n),
        }

    vit_s = _stats(vit_hyp, "ViT")
    cnn_s = _stats(cnn_hyp, "CNN")

    lines = []
    lines.append("=" * 80)
    lines.append("  VOCABULARY & HALLUCINATION ANALYSIS")
    lines.append("=" * 80)

    lines.append("\n── Global Statistics ─────")
    lines.append(f"  {'Metric':<35} {'ViT':>10} {'CNN':>10}")
    lines.append("  " + "-" * 57)
    rows = [
        ("Unique vocab generated",      vit_s["vocab_size"],              cnn_s["vocab_size"]),
        ("Total tokens generated",      vit_s["total_tokens"],            cnn_s["total_tokens"]),
        ("Mean type-token ratio",        f"{vit_s['mean_ttr']:.4f}",       f"{cnn_s['mean_ttr']:.4f}"),
        ("Mean per-image halluci. rate", f"{vit_s['mean_hallucination_rate']:.4f}",
                                         f"{cnn_s['mean_hallucination_rate']:.4f}"),
    ]
    for label, v, c in rows:
        lines.append(f"  {label:<35} {str(v):>10} {str(c):>10}")

    lines.append(
        "\n  NOTE: Hallucination rate = fraction of unique words in hypothesis\n"
        "        that appear in none of the 5 reference captions for that image.\n"
        "        Some 'hallucinations' are valid synonyms not covered by references."
    )

    def _side_by_side(title, vit_words, cnn_words, n):
        out = [f"\n── {title} (top {n}) ────────────────────────────────────────────────────"]
        out.append(f"  {'Rank':<6} {'ViT word':<20} {'ViT count':>10}    {'CNN word':<20} {'CNN count':>10}")
        out.append("  " + "-" * 70)
        for i, ((vw, vc), (cw, cc)) in enumerate(
            zip(vit_words[:n], cnn_words[:n]), 1
        ):
            out.append(f"  {i:<6} {vw:<20} {vc:>10}    {cw:<20} {cc:>10}")
        return out

    lines += _side_by_side(
        "Most Hallucinated Words (in hyp, absent from all refs)",
        vit_s["top_hallucinated"], cnn_s["top_hallucinated"], top_n,
    )
    lines += _side_by_side(
        "Most Missed Words (in refs, absent from hyp)",
        vit_s["top_missed"], cnn_s["top_missed"], top_n,
    )

    # Words hallucinated by ViT but not CNN (ViT-specific)
    vit_hall_set = {w for w, _ in vit_s["top_hallucinated"]}
    cnn_hall_set = {w for w, _ in cnn_s["top_hallucinated"]}
    vit_only = sorted(vit_hall_set - cnn_hall_set)
    cnn_only = sorted(cnn_hall_set - vit_hall_set)
    shared_hall = sorted(vit_hall_set & cnn_hall_set)

    lines.append(f"\n── Hallucination Overlap (among top-{top_n}) ──────────────────────────────")
    lines.append(f"  ViT-only hallucinations ({len(vit_only)}):  {', '.join(vit_only) or 'none'}")
    lines.append(f"  CNN-only hallucinations ({len(cnn_only)}):  {', '.join(cnn_only) or 'none'}")
    lines.append(f"  Shared by both ({len(shared_hall)}): {', '.join(shared_hall) or 'none'}")

    out_path = out_dir / "vocab_hallucination.txt"
    out_path.write_text("\n".join(lines))
    print(f"  Saved → {out_path}")
    print(f"\n  {'Metric':<35} {'ViT':>8} {'CNN':>8}")
    print("  " + "-" * 53)
    print(f"  {'Vocab size':<35} {vit_s['vocab_size']:>8} {cnn_s['vocab_size']:>8}")
    print(f"  {'Mean TTR':<35} {vit_s['mean_ttr']:>8.4f} {cnn_s['mean_ttr']:>8.4f}")
    print(f"  {'Mean hallucination rate':<35} {vit_s['mean_hallucination_rate']:>8.4f} {cnn_s['mean_hallucination_rate']:>8.4f}")
    print(f"\n  Top-5 hallucinated words:")
    print(f"    ViT: {[w for w, _ in vit_s['top_hallucinated'][:5]]}")
    print(f"    CNN: {[w for w, _ in cnn_s['top_hallucinated'][:5]]}")


def main():
    import argparse
    from evaluate import _load_vit_generator, _load_cnn_generator
    import logging

    parser = argparse.ArgumentParser()
    parser.add_argument("--vit-checkpoint", type=Path, default=Path("checkpoints/vit/best.pt"))
    parser.add_argument("--cnn-checkpoint", type=Path, default=Path("checkpoints/cnn/best_epoch18.pt"))
    parser.add_argument("--data-root",      type=Path, default=Path("data/datasets/flickr8k"))
    parser.add_argument("--batch-size",     type=int,  default=32)
    parser.add_argument("--max-len",        type=int,  default=30)
    parser.add_argument("--device",         type=str,  default=None)
    parser.add_argument("--out-dir",        type=Path, default=Path("analysis"))
    parser.add_argument("--attn-best",      type=int,  default=5)
    parser.add_argument("--attn-worst",     type=int,  default=5)
    args = parser.parse_args()

    logger_setup()
    log = logging.getLogger("image_caption")

    device = torch.device(args.device) if args.device else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"\nDevice: {device}")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Load test data once
    print("\nLoading test split...")
    transform, image_to_refs, unique_fnames = load_test_data(args.data_root)

    # Load models
    print("Loading models...")
    vit_gen = _load_vit_generator(args.vit_checkpoint, args.data_root, device)
    cnn_gen = _load_cnn_generator(args.cnn_checkpoint, args.data_root, device)

    # Run inference for both
    print("\nRunning inference...")
    vit_hyp = run_inference(vit_gen, unique_fnames, image_to_refs,
                            args.data_root, transform, args.batch_size, args.max_len, device, "ViT")
    cnn_hyp = run_inference(cnn_gen, unique_fnames, image_to_refs,
                            args.data_root, transform, args.batch_size, args.max_len, device, "CNN")

    print(f"\n{'='*60}")
    print("  ANALYSIS 1: FAILURE MODES")
    print(f"{'='*60}")
    analyze_failures(vit_hyp, cnn_hyp, image_to_refs, unique_fnames,
                     args.data_root, args.out_dir / "failure_modes")

    print(f"\n{'='*60}")
    print("  ANALYSIS 2: VOCABULARY & HALLUCINATION")
    print(f"{'='*60}")
    analyze_vocab(vit_hyp, cnn_hyp, image_to_refs, unique_fnames,
                  args.out_dir / "vocab")


if __name__ == "__main__":
    main()
