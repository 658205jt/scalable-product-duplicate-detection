import re
from collections import defaultdict
from itertools import combinations
import numpy as np


# Regexes from Hartveld et al. (2018) Section 3.2
MW_TITLE_RE = re.compile(
    r'[a-zA-Z0-9]*(?:(?:[0-9]+[^0-9, ]+)|(?:[^0-9, ]+[0-9]+))[a-zA-Z0-9]*'
)
MW_VALUE_RE = re.compile(r'^\d+(?:\.\d+)?[a-zA-Z]+$|^\d+(?:\.\d+)?$')

KNOWN_BRANDS = {
    'affinity', 'coby', 'compaq', 'craig', 'elo', 'epson', 'hannspree', 'hp',
    'haier', 'hello kitty', 'hisense', 'jvc', 'lg', 'magnavox', 'nec', 'naxa',
    'panasonic', 'philips', 'proscan', 'pyle', 'rca', 'sigmac', 'samsung',
    'sansui', 'sanyo', 'sceptre', 'seiki', 'sharp', 'sony', 'sunbritetv',
    'supersonic', 'toshiba', 'upstar', 'vizio', 'viewsonic', 'westinghouse',
    'insignia', 'dynex', 'element', 'emerson', 'funai', 'mitsubishi',
    'pioneer', 'hitachi', 'tcl', 'polaroid', 'apex', 'curtis', 'gpx',
}

BRAND_ALIASES = {
    'jvc tv': 'jvc',
    'lg electronics': 'lg',
    'pansonic': 'panasonic',
}

def clean_msmp_text(text: str) -> str:
    """Data cleaning per Hartveld et al. (2018) Section 3.1 & Table 1."""
    s = str(text).lower()
    s = re.sub(r'(\d)\s*[-]?\s*"', r'\1inch', s)
    s = re.sub(r'(\d)\s*[-]?\s*(?:inches|inch)\b', r'\1inch', s)
    s = re.sub(r'(\d)\s*[-]?\s*(?:hertz|hz)\b', r'\1hz', s)
    return s

def extract_brand(item: dict) -> str | None:
    """Extract normalized brand from featuresMap or product title."""
    fmap = item.get('featuresMap', {})
    for k, v in fmap.items():
        if k.strip().lower() == 'brand':
            b = str(v).strip().lower()
            b = BRAND_ALIASES.get(b, b)
            if b:
                return b
    title_low = item.get('title', '').lower()
    words = set(re.findall(r'[a-z]+', title_low))
    for b in KNOWN_BRANDS:
        if ' ' in b:
            if b in title_low:
                return b
        elif b in words:
            return b
    return None


def _tokenize_for_mw(text: str) -> list[str]:
    """Split cleaned text into tokens, stripping outer grouping punctuation."""
    tokens = []
    for raw in re.split(r'[\s,]+', text):
        tok = raw.strip('()[]:;')
        if tok:
            tokens.append(tok)
    return tokens


def _qgrams(s: str, q: int = 3) -> tuple[dict[str, int], int]:
    if not s:
        return {}, 0
    if len(s) < q:
        return {s: 1}, 1
    counts = defaultdict(int)
    n = len(s) - q + 1
    for idx in range(n):
        counts[s[idx:idx + q]] += 1
    return dict(counts), n


def _qgram_sim_pre(q1: dict[str, int], n1: int, q2: dict[str, int], n2: int) -> float:
    if n1 == 0 or n2 == 0:
        return 0.0
    if q1 is q2:
        return 1.0
    if len(q1) > len(q2):
        q1, q2 = q2, q1
    overlap = sum(min(c, q2[g]) for g, c in q1.items() if g in q2)
    return (2.0 * overlap) / (n1 + n2)


def _split_mw_alpha_num(mw: str) -> tuple[str, str]:
    non_num = re.sub(r'[0-9.]+', '', mw)
    num = re.sub(r'[^0-9.]+', '', mw)
    if '.' in num:
        num = num.rstrip('0').rstrip('.')
    return non_num, num


def extract_product_features(raw_products: list[dict]) -> list[dict]:
    """Pre-extract cleaned titles, key-value pairs, q-grams, model words, and brands."""
    processed = []
    for p in raw_products:
        title_clean = clean_msmp_text(p.get('title', ''))
        title_tokens = _tokenize_for_mw(title_clean)
        title_mws = {tok for tok in title_tokens if MW_TITLE_RE.fullmatch(tok)}
        title_words = set(re.findall(r'[a-z0-9]+', title_clean))

        title_mw_by_alpha = defaultdict(set)
        for m in title_mws:
            a, n = _split_mw_alpha_num(m)
            if a and n:
                title_mw_by_alpha[a].add(n)

        kv_list = []
        value_mws_title_fmt = set()
        value_mws_num = set()
        for k, v in p.get('featuresMap', {}).items():
            kc = clean_msmp_text(k).strip()
            vc = clean_msmp_text(v).strip()
            kq, kn = _qgrams(kc, 3)
            vq, vn = _qgrams(vc, 3)

            val_mws = set()
            for tok in _tokenize_for_mw(vc):
                if MW_TITLE_RE.fullmatch(tok):
                    value_mws_title_fmt.add(tok)
                    val_mws.add(tok)
                if MW_VALUE_RE.match(tok):
                    num_part = re.sub(r'[a-zA-Z]+$', '', tok)
                    if num_part:
                        value_mws_num.add(num_part)
                        val_mws.add(num_part)
            kv_list.append((kc, kq, kn, vq, vn, val_mws))

        processed.append({
            'modelID': p['modelID'],
            'shop': p['shop'],
            'brand': extract_brand(p),
            'title_clean': title_clean,
            'title_words': title_words,
            'title_mws': title_mws,
            'title_mw_by_alpha': dict(title_mw_by_alpha),
            'kv_list': kv_list,
            'value_mws_title_fmt': value_mws_title_fmt,
            'value_mws_num': value_mws_num,
        })
    return processed


def _next_prime(n: int) -> int:
    cand = max(n + 1, 2)
    if cand % 2 == 0 and cand > 2:
        cand += 1
    while True:
        is_p = True
        d = 3
        while d * d <= cand:
            if cand % d == 0:
                is_p = False
                break
            d += 2
        if is_p:
            return cand
        cand += 2


def build_minhash_signatures(processed: list[dict], seed: int = 42) -> np.ndarray:
    """Algorithm 1 + Section 3.3 MinHash signature matrix (k = 50% of |MW|)."""
    mw_title_vocab = set()
    mw_value_vocab = set()
    for p in processed:
        mw_title_vocab.update(p['title_mws'])
        mw_value_vocab.update(p['value_mws_num'])

    mw_vocab = sorted(mw_title_vocab | mw_value_vocab)
    mw_to_idx = {mw: idx for idx, mw in enumerate(mw_vocab)}
    n_rows = len(mw_vocab)
    n_prods = len(processed)

    if n_rows == 0:
        return np.zeros((1, n_prods), dtype=np.int64)

    k = max(1, n_rows // 2)
    prime = _next_prime(n_rows)
    rng = np.random.default_rng(seed)
    a = rng.integers(1, prime, size=k, dtype=np.int64)
    b = rng.integers(0, prime, size=k, dtype=np.int64)

    sig = np.full((k, n_prods), prime, dtype=np.int64)
    for col, p in enumerate(processed):
        active = set()
        for mw in p['title_mws']:
            active.add(mw_to_idx[mw])
        for mw in p['value_mws_title_fmt']:
            if mw in mw_title_vocab:
                active.add(mw_to_idx[mw])
        for mw in p['value_mws_num']:
            active.add(mw_to_idx[mw])
        if active:
            rows_idx = np.fromiter(active, dtype=np.int64, count=len(active))
            hashes = (a[:, None] + b[:, None] * rows_idx[None, :]) % prime
            sig[:, col] = hashes.min(axis=1)

    return sig


def choose_band_row_configs(sig_len: int, targets: list[float]) -> list[tuple[int, int, float]]:
    """Select (b, r, approx_t) pairs with b*r <= sig_len closest to each target threshold t."""
    selected = []
    seen = set()
    for target_t in targets:
        best = None
        best_score = (float('inf'), float('inf'))
        for r in range(2, min(sig_len, 40) + 1):
            b = sig_len // r
            if b < 1:
                continue
            approx_t = (1.0 / b) ** (1.0 / r)
            diff = abs(approx_t - target_t)
            waste = sig_len - b * r
            score = (diff, waste)
            if score < best_score:
                best_score = score
                best = (b, r, approx_t)
        if best is not None and (best[0], best[1]) not in seen:
            seen.add((best[0], best[1]))
            selected.append(best)
    return selected


def lsh_candidate_pairs(sig: np.ndarray, bands: int, rows_per_band: int) -> set[tuple[int, int]]:
    """Section 3.3 LSH banding: collect all pairs hashed to the same bucket at least once."""
    n_prods = sig.shape[1]
    candidates = set()
    for band_idx in range(bands):
        start = band_idx * rows_per_band
        end = start + rows_per_band
        buckets = defaultdict(list)
        for col in range(n_prods):
            buckets[sig[start:end, col].tobytes()].append(col)
        for bucket_items in buckets.values():
            if len(bucket_items) > 1:
                for i, j in combinations(sorted(bucket_items), 2):
                    candidates.add((i, j))
    return candidates


def _tmwm_similarity(p1: dict, p2: dict, alpha: float = 0.602, beta: float = 0.40) -> float:
    """Title Model Words Method similarity per van Bezu et al. (2015); returns -1 on conflict."""
    by_a1 = p1['title_mw_by_alpha']
    by_a2 = p2['title_mw_by_alpha']
    for a, nums1 in by_a1.items():
        if a in by_a2 and not (nums1 & by_a2[a]):
            return -1.0

    w1, w2 = p1['title_words'], p2['title_words']
    cos_sim = len(w1 & w2) / ((len(w1) * len(w2)) ** 0.5) if (w1 and w2) else 0.0
    if cos_sim >= alpha:
        return 1.0

    mw1, mw2 = p1['title_mws'], p2['title_mws']
    mw_sim = len(mw1 & mw2) / len(mw1 | mw2) if (mw1 or mw2) else 0.0
    return beta * cos_sim + (1.0 - beta) * mw_sim


def msm_pair_similarity(
    p1: dict, p2: dict, gamma: float = 0.756, mu: float = 0.650, alpha: float = 0.602, beta: float = 0.40
) -> float:
    """Multi-component Similarity Method (van Bezu et al. 2015 / Hartveld et al. 2018 Sec 3.4)."""
    kv1 = p1['kv_list']
    kv2 = p2['kv_list']

    # 1. Match keys using precomputed 3-grams >= gamma (greedy best match)
    key_matches = []
    for i1, (k1, kq1, kn1, _, _, _) in enumerate(kv1):
        for i2, (k2, kq2, kn2, _, _, _) in enumerate(kv2):
            ks = 1.0 if k1 == k2 else _qgram_sim_pre(kq1, kn1, kq2, kn2)
            if ks >= gamma:
                key_matches.append((ks, i1, i2))
    key_matches.sort(reverse=True)

    used1, used2 = set(), set()
    sim_sum = 0.0
    w_sum = 0.0
    matched_count = 0
    for ks, i1, i2 in key_matches:
        if i1 not in used1 and i2 not in used2:
            used1.add(i1)
            used2.add(i2)
            vs = _qgram_sim_pre(kv1[i1][3], kv1[i1][4], kv2[i2][3], kv2[i2][4])
            sim_sum += ks * vs
            w_sum += ks
            matched_count += 1

    avg_sim = (sim_sum / w_sum) if w_sum > 0.0 else 0.0

    # 2. HSM on unmatched key-value pairs
    unmatched_mw1 = set()
    for i1, item in enumerate(kv1):
        if i1 not in used1:
            unmatched_mw1.update(item[5])

    unmatched_mw2 = set()
    for i2, item in enumerate(kv2):
        if i2 not in used2:
            unmatched_mw2.update(item[5])

    mw_union = unmatched_mw1 | unmatched_mw2
    mw_perc = (len(unmatched_mw1 & unmatched_mw2) / len(mw_union)) if mw_union else 0.0

    # 3. TMWM on product titles
    title_sim = _tmwm_similarity(p1, p2, alpha=alpha, beta=beta)

    min_features = min(len(kv1), len(kv2))
    theta1 = ((1.0 - mu) * (matched_count / min_features)) if min_features > 0 else 0.0
    theta2 = 1.0 - mu - theta1
    if title_sim < 0.0:
        return theta1 * avg_sim + theta2 * mw_perc
    return theta1 * avg_sim + theta2 * mw_perc + mu * title_sim


def compute_msm_dissimilarities(
    processed: list[dict], candidates: set[tuple[int, int]], sim_cache: dict = None
) -> dict[tuple[int, int], float]:
    """Compute finite dissimilarities (1 - sim) for valid candidate pairs; inf otherwise."""
    dissim = {}
    for i, j in candidates:
        p1, p2 = processed[i], processed[j]
        if p1['shop'] == p2['shop']:
            continue
        if p1['brand'] is not None and p2['brand'] is not None and p1['brand'] != p2['brand']:
            continue
        pair = (i, j) if i < j else (j, i)
        if sim_cache is not None and pair in sim_cache:
            s = sim_cache[pair]
        else:
            s = msm_pair_similarity(p1, p2)
            if sim_cache is not None:
                sim_cache[pair] = s
        dissim[pair] = 1.0 - s
    return dissim


def adapted_single_linkage(
    n_items: int, dissim: dict[tuple[int, int], float], eps: float
) -> set[tuple[int, int]]:
    """Adapted hierarchical single-linkage clustering (Section 3.4)."""
    edges = sorted((d, i, j) for (i, j), d in dissim.items() if d <= eps)
    finite_pairs = set(dissim.keys())
    parent = list(range(n_items))
    members = [{i} for i in range(n_items)]

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for _, i, j in edges:
        ri, rj = find(i), find(j)
        if ri == rj:
            continue
        valid = True
        for u in members[ri]:
            for v in members[rj]:
                pair = (u, v) if u < v else (v, u)
                if pair not in finite_pairs:
                    valid = False
                    break
            if not valid:
                break
        if valid:
            if len(members[ri]) < len(members[rj]):
                ri, rj = rj, ri
            parent[rj] = ri
            members[ri].update(members[rj])
            members[rj].clear()

    predicted = set()
    for root in range(n_items):
        if parent[root] == root and len(members[root]) > 1:
            for u, v in combinations(sorted(members[root]), 2):
                predicted.add((u, v))
    return predicted
