
"""
pipeline.py
Two-Stage Fabricated Numeric Entry Detector (CMSC 170 Final Project)
Authors: Cedric P. Siosana & Dave Christian R. Royo

Stage 1: Positional + Adjacent-Digram Naive Bayes (log-likelihood ratio vs. uniform)
Stage 2: Shannon & Cross-Entropy Deviations (digit bias, 1..4 repeat multiplicity, Benford's Law)
Fusion : Gaussian likelihoods P(x | Fake) and P(x | Real) combined via Law of Total Probability
"""

import argparse
import math
import random
from collections import Counter

# 160 authentic human-generated numeric entries (16 rows x 10 entries)
RAW_HUMAN_ROWS = [
    ["2345", "8645", "6432", "1853", "5319", "7601", "3427", "6459", "1394", "8271"],
    ["1004", "8030", "3030", "1234", "2004", "1974", "1972", "4010", "2013", "2026"],
    ["1352", "1673", "7640", "6754", "2421", "3452", "9068", "8923", "5623", "7845"],
    ["3791", "2916", "1062", "9971", "2751", "1023", "5495", "9205", "9022", "6391"],
    ["7704", "3308", "1580", "2848", "2649", "5828", "3702", "9324", "8297", "7259"],
    ["1693", "6199", "5291", "9079", "7308", "1786", "6193", "6193", "6397", "1793"],
    ["5672", "7890", "2364", "3412", "6785", "5923", "3109", "9657", "7856", "4532"],
    ["7200", "8109", "7208", "7202", "7292", "7293", "9202", "6282", "9283", "9183"],
    ["2005", "1309", "1313", "1245", "9090", "8080", "2500", "5002", "1123", "01920"],
    ["8170", "1010", "5634", "4857", "2039", "2005", "8765", "1004", "6581", "3245"],
    ["1920", "7890", "5234", "6528", "1593", "5793", "9850", "5687", "8941", "7625"],
    ["5555", "09122", "1099", "002234", "7801", "2267", "6767", "9859", "1057", "4516"],
    ["4217", "1995", "8364", "9362", "1924", "1896", "4932", "6767", "5278", "9631"],
    ["1011", "2003", "1104", "1143", "1024", "1000", "3002", "1234", "5678", "9999"],
    ["1111", "1289", "9567", "5486", "6654", "3876", "2927", "1990", "2026", "5034"],
    ["8722", "8937", "6732", "9434", "6728", "2229", "3292", "7822", "6663", "9938"],
]

DIGITS = "0123456789"
FIRST_DIGITS = "123456789"
MULTS = [1, 2, 3, 4]

# Theoretical reference distributions for 4-digit integers in 1000..9999
BENFORD = {str(d): math.log10(1.0 + 1.0 / d) for d in range(1, 10)}
RAND_MULT = {1: 4536 / 9000, 2: 4131 / 9000, 3: 324 / 9000, 4: 9 / 9000}


def normalize_entry(raw: str) -> tuple[str, bool]:
    """Strip leading zeros from raw survey strings so entries map to 4-digit integers (1000..9999)."""
    cleaned = raw.strip()
    was_modified = False
    if len(cleaned) != 4 or cleaned.startswith("0"):
        stripped = cleaned.lstrip("0")
        if len(stripped) == 4 and stripped.isdigit():
            cleaned = stripped
            was_modified = True
        else:
            cleaned = stripped.zfill(4)[:4]
            was_modified = True
    return cleaned, was_modified


def load_human_dataset():
    cleaned_data = []
    anomalies = []
    for row in RAW_HUMAN_ROWS:
        for raw in row:
            norm, changed = normalize_entry(raw)
            cleaned_data.append(norm)
            if changed:
                anomalies.append((raw, norm))
    return cleaned_data, anomalies


def max_multiplicity(s: str) -> int:
    return max(Counter(s).values())


def empirical_dist(items, keys, alpha: float = 0.0) -> dict:
    counts = Counter(items)
    denom = len(items) + alpha * len(keys)
    return {k: (counts[k] + alpha) / denom for k in keys}


def shannon_entropy(p: dict) -> float:
    return -sum(v * math.log2(v) for v in p.values() if v > 0)


def cross_entropy(p: dict, q: dict) -> float:
    return -sum(p[k] * math.log2(q[k]) for k in p if p[k] > 0)


def normal_pdf(x: float, mu: float, sigma: float) -> float:
    sigma = max(sigma, 1e-6)
    z = (x - mu) / sigma
    return math.exp(-0.5 * z * z) / (sigma * math.sqrt(2.0 * math.pi))


def mean_std(vals) -> tuple[float, float]:
    mu = sum(vals) / len(vals)
    var = sum((v - mu) ** 2 for v in vals) / max(1, len(vals) - 1)
    return mu, math.sqrt(var)


# ---------------------------------------------------------------------------
# Baseline: Simple Repeat-Avoidance Threshold Rule
# ---------------------------------------------------------------------------
class RepeatRateBaseline:
    """Predicts Fake (Human) if the batch has fewer repeated digits than random expectation."""

    def fit(self, human_train_seqs: list[str]):
        human_distinct_rate = sum(max_multiplicity(s) == 1 for s in human_train_seqs) / len(human_train_seqs)
        self.threshold = 0.5 * (human_distinct_rate + RAND_MULT[1])
        return self

    def predict_batch(self, batch: list[str]) -> int:
        distinct_rate = sum(max_multiplicity(s) == 1 for s in batch) / len(batch)
        return 1 if distinct_rate >= self.threshold else 0


# ---------------------------------------------------------------------------
# Stage 1: Positional + Adjacent-Digram Naive Bayes
# ---------------------------------------------------------------------------
class Stage1NaiveBayes:
    def __init__(self, alpha: float = 1.0, digram_weight: float = 0.5):
        self.alpha = alpha
        self.digram_weight = digram_weight

    def fit(self, human_seqs: list[str]):
        self.pos_counts = [Counter() for _ in range(4)]
        self.di_counts = Counter()
        for s in human_seqs:
            for pos, ch in enumerate(s):
                self.pos_counts[pos][ch] += 1
            for a, b in zip(s, s[1:]):
                self.di_counts[a + b] += 1
        self.n_seqs = len(human_seqs)
        self.n_di = self.n_seqs * 3
        return self

    def sequence_llr(self, s: str) -> float:
        """Log2 likelihood ratio: log2 P(s | Human_NB) - log2 P(s | Uniform_1000..9999)."""
        lp_h, lp_r = 0.0, 0.0
        for pos, ch in enumerate(s):
            k = 9 if pos == 0 else 10
            lp_h += math.log2((self.pos_counts[pos][ch] + self.alpha) / (self.n_seqs + self.alpha * k))
            lp_r += math.log2(1.0 / k)

        for a, b in zip(s, s[1:]):
            lp_h += self.digram_weight * math.log2((self.di_counts[a + b] + 0.5) / (self.n_di + 0.5 * 100))
            lp_r += self.digram_weight * math.log2(0.01)

        return lp_h - lp_r


# ---------------------------------------------------------------------------
# Stage 2 + Bayesian Fusion: Cross-Entropy Deviations + Law of Total Probability
# ---------------------------------------------------------------------------
class JointBatchFakeDetector:
    """
    Computes P(All k items in batch are Fake | x_1, ..., x_k) via:
      1. Stage 1 Naive Bayes sequence log-likelihood ratio
      2. Stage 2 Cross-Entropy deviations (digit bias, 1..4 repeat multiplicity, Benford's Law)
      3. Gaussian likelihood densities N(mu, sigma^2) fused with the Law of Total Probability
    """

    def __init__(self, prior_fake: float = 0.5, active_features: tuple[int, ...] = (0, 1, 2, 3)):
        self.prior_fake = prior_fake
        self.prior_real = 1.0 - prior_fake
        self.active_features = active_features

    @staticmethod
    def _extract_item_features(s: str, nb: Stage1NaiveBayes, q_dig: dict, q_mult: dict) -> list[float]:
        s1_nb = nb.sequence_llr(s)

        p_dig = empirical_dist(s, DIGITS, alpha=0.0)
        dev_dig = cross_entropy(p_dig, q_dig) - math.log2(10)

        p_mult = empirical_dist([max_multiplicity(s)], MULTS, alpha=0.0)
        dev_mult = cross_entropy(p_mult, q_mult) - cross_entropy(p_mult, RAND_MULT)

        p_first = empirical_dist([s[0]], FIRST_DIGITS, alpha=0.0)
        dev_benf = cross_entropy(p_first, BENFORD) - math.log2(9)

        return [s1_nb, dev_dig, dev_mult, dev_benf]

    def fit(self, human_train_seqs: list[str], rng: random.Random, null_items: int = 1000):
        self.nb = Stage1NaiveBayes().fit(human_train_seqs)
        self.q_dig = empirical_dist("".join(human_train_seqs), DIGITS, alpha=1.0)
        self.q_mult = empirical_dist([max_multiplicity(s) for s in human_train_seqs], MULTS, alpha=0.5)

        # Leave-one-out on human training items for unbiased P(x_i | Fake) Gaussian parameters
        fake_mat = []
        for idx, s in enumerate(human_train_seqs):
            sub = human_train_seqs[:idx] + human_train_seqs[idx + 1 :]
            nb_sub = Stage1NaiveBayes().fit(sub)
            qd_sub = empirical_dist("".join(sub), DIGITS, alpha=1.0)
            qm_sub = empirical_dist([max_multiplicity(x) for x in sub], MULTS, alpha=0.5)
            fake_mat.append(self._extract_item_features(s, nb_sub, qd_sub, qm_sub))

        self.fake_gauss = [mean_std(col) for col in zip(*fake_mat)]

        # Uniform random baseline items (1000..9999) for P(x_i | Real) Gaussian parameters
        rand_seqs = [str(rng.randint(1000, 9999)) for _ in range(null_items)]
        real_mat = [self._extract_item_features(s, self.nb, self.q_dig, self.q_mult) for s in rand_seqs]
        self.real_gauss = [mean_std(col) for col in zip(*real_mat)]
        return self

    def predict_proba_batch_fake(self, batch: list[str]) -> float:
        joint_ll_fake = 0.0
        joint_ll_real = 0.0

        for raw in batch:
            s, _ = normalize_entry(raw)
            feats = self._extract_item_features(s, self.nb, self.q_dig, self.q_mult)
            for idx in self.active_features:
                xi = feats[idx]
                mf, sf = self.fake_gauss[idx]
                mr, sr = self.real_gauss[idx]
                joint_ll_fake += math.log(max(normal_pdf(xi, mf, sf), 1e-300))
                joint_ll_real += math.log(max(normal_pdf(xi, mr, sr), 1e-300))

        # Law of Total Probability: P(x) = P(x|Fake)P(Fake) + P(x|Real)P(Real)
        a = joint_ll_fake + math.log(self.prior_fake)
        b = joint_ll_real + math.log(self.prior_real)
        m = max(a, b)
        p_batch_and_fake = math.exp(a - m)
        p_batch_total = p_batch_and_fake + math.exp(b - m)
        return p_batch_and_fake / p_batch_total


# ---------------------------------------------------------------------------
# Evaluation & Test Suite (Normal, Edge, and Failure Cases)
# ---------------------------------------------------------------------------
def evaluate_kfold(human_data: list[str], batch_size: int = 10, k_folds: int = 8, n_seeds: int = 10):
    acc_base, acc_s1, acc_s2, acc_joint = [], [], [], []
    tp = fn = fp = tn = 0

    for seed in range(n_seeds):
        rng = random.Random(700 + seed)
        h_shuf = human_data[:]
        rng.shuffle(h_shuf)

        h_batches = [h_shuf[i : i + batch_size] for i in range(0, len(h_shuf), batch_size)]
        n = len(h_batches)
        r_batches = [[str(rng.randint(1000, 9999)) for _ in range(batch_size)] for _ in range(n)]

        idx = list(range(n))
        rng.shuffle(idx)
        folds = [idx[i::k_folds] for i in range(k_folds)]

        cb = c1 = c2 = cj = tot = 0
        for f in range(k_folds):
            tr_seqs = [num for j in range(k_folds) if j != f for i in folds[j] for num in h_batches[i]]
            te_h = [h_batches[i] for i in folds[f]]
            te_r = [r_batches[i] for i in folds[f]]

            baseline = RepeatRateBaseline().fit(tr_seqs)
            detector = JointBatchFakeDetector(prior_fake=0.5).fit(tr_seqs, rng)

            for true_label, batches in [(1, te_h), (0, te_r)]:
                for b in batches:
                    cb += int(baseline.predict_batch(b) == true_label)

                    detector.active_features = (0,)
                    c1 += int((detector.predict_proba_batch_fake(b) >= 0.5) == true_label)

                    detector.active_features = (1, 2, 3)
                    c2 += int((detector.predict_proba_batch_fake(b) >= 0.5) == true_label)

                    detector.active_features = (0, 1, 2, 3)
                    pred = int(detector.predict_proba_batch_fake(b) >= 0.5)
                    cj += int(pred == true_label)
                    tot += 1

                    if true_label == 1 and pred == 1:
                        tp += 1
                    elif true_label == 1 and pred == 0:
                        fn += 1
                    elif true_label == 0 and pred == 1:
                        fp += 1
                    else:
                        tn += 1

        acc_base.append(cb / tot)
        acc_s1.append(c1 / tot)
        acc_s2.append(c2 / tot)
        acc_joint.append(cj / tot)

    return {
        "baseline": sum(acc_base) / n_seeds,
        "stage1": sum(acc_s1) / n_seeds,
        "stage2": sum(acc_s2) / n_seeds,
        "joint": sum(acc_joint) / n_seeds,
        "confusion": (tp, fn, fp, tn),
    }


def run_test_cases(detector: JointBatchFakeDetector, rng: random.Random):
    """10 structured test cases covering normal, edge, and known failure modes."""
    cases = [
        ("TC01 [Normal - Human Year/Distinct]", ["1984", "2019", "4729", "8361", "5104", "1998", "2024", "7391", "3456", "6182"], "Fake"),
        ("TC02 [Normal - Human Keyboard Walk]", ["2345", "1234", "5678", "8765", "4321", "1352", "2421", "3452", "5623", "7845"], "Fake"),
        ("TC03 [Normal - Uniform PRNG Seed A]", [str(rng.randint(1000, 9999)) for _ in range(10)], "Real"),
        ("TC04 [Normal - Uniform PRNG Seed B]", [str(rng.randint(1000, 9999)) for _ in range(10)], "Real"),
        ("TC05 [Normal - Medium 5-Item Human]", ["1974", "2004", "6432", "8271", "5319"], "Fake"),
        ("TC06 [Normal - Medium 5-Item PRNG]", [str(rng.randint(1000, 9999)) for _ in range(5)], "Real"),
        ("TC07 [Edge - Leading Zeros Normalized]", ["01920", "09122", "002234", "1995", "2026"], "Fake"),
        ("TC08 [Edge - Single-Item Inference]", ["1990"], "Fake"),
        ("TC09 [Failure Mode - High-Repeat Human]", ["7200", "7202", "7292", "9202", "6282", "5555", "9999", "1111", "1000", "3030"], "Fake"),
        ("TC10 [Failure Mode - Lucky Distinct PRNG]", ["4819", "7305", "9261", "5084", "6147", "8520", "3974", "6402", "5718", "8039"], "Real"),
    ]

    print("\n=== Structured Evaluation Suite (10 Normal, Edge, and Failure Cases) ===")
    for name, batch, expected in cases:
        prob = detector.predict_proba_batch_fake(batch)
        verdict = "Fake" if prob >= 0.5 else "Real"
        status = "PASS" if verdict == expected else "FAIL (Expected " + expected + ")"
        print(f"{name:42s} -> P(Fake)={prob:.4f} [{verdict:4s}] | {status}")


def main():
    parser = argparse.ArgumentParser(description="Two-Stage Fabricated Numeric Entry Detector")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--batch", nargs="+", help="Custom 4-digit numbers to evaluate live")
    args = parser.parse_args()

    human_data, anomalies = load_human_dataset()
    p_dig = empirical_dist("".join(human_data), DIGITS)
    p_mult = empirical_dist([max_multiplicity(s) for s in human_data], MULTS)
    p_first = empirical_dist([s[0] for s in human_data], FIRST_DIGITS)

    print("=== Dataset & Information-Theoretic Summary (N = 160 Authentic Human Entries) ===")
    print(f"Normalized leading-zero anomalies ({len(anomalies)}): {anomalies}")
    print(f"Digit Shannon Entropy H(P_human)  : {shannon_entropy(p_dig):.4f} bits (Uniform max = {math.log2(10):.4f})")
    print(f"Repeat Multiplicity Counts (1..4) : {dict(sorted(Counter(max_multiplicity(s) for s in human_data).items()))}")
    print(f"Multiplicity CE H(P_human, Q_rand): {cross_entropy(p_mult, RAND_MULT):.4f} bits")
    print(f"Benford CE H(P_first, Q_Benford)  : {cross_entropy(p_first, BENFORD):.4f} bits")

    print("\n=== 8-Fold Cross-Validation Benchmark (10 Seeds, N = 160) ===")
    for bs in (1, 5, 10):
        res = evaluate_kfold(human_data, batch_size=bs, k_folds=8, n_seeds=10)
        tp, fn, fp, tn = res["confusion"]
        print(
            f"Batch={bs:2d} | Baseline={res['baseline']:.3f} | Stage1_NB={res['stage1']:.3f} | "
            f"Stage2_CE={res['stage2']:.3f} | Joint_TotalProb={res['joint']:.3f} "
            f"(TP={tp}, FN={fn}, FP={fp}, TN={tn})"
        )

    rng = random.Random(args.seed)
    full_detector = JointBatchFakeDetector(prior_fake=0.5).fit(human_data, rng)

    if args.batch:
        prob = full_detector.predict_proba_batch_fake(args.batch)
        label = "Fake (Human-Fabricated)" if prob >= 0.5 else "Real (Uniform Random)"
        print("\n=== Live Input Evaluation ===")
        print(f"Input batch: {args.batch}")
        print(f"P(Entire Batch is Fake) = {prob:.4f} -> {label}")
    else:
        run_test_cases(full_detector, rng)


if __name__ == "__main__":
    main()
