"""Greedy speculative decoding on top of llmengine.Model.

A cheap drafter guesses the next k tokens; the target model checks all of them
in one chunk (Model.verify) and keeps the longest prefix that matches its own
greedy choice, plus one token of its own. With greedy verification the output
is the target's greedy output, only produced in fewer target passes.

Two drafters:
  * DraftModelDrafter: a smaller model of the same family (Qwen2.5-0.5B for
    Qwen2.5-1.5B), shares the tokenizer.
  * PromptLookupDrafter: copies the tokens that followed the last earlier
    occurrence of the current n-gram (no model at all). Pays off when the
    answer repeats spans of the prompt, as when pulling a company name and
    role out of an email.

Draft length: fixed k, or adaptive. The adaptive policy keeps a running
estimate of the per-token acceptance rate a and picks the k that maximises
expected tokens per second,
    E(k) / (k * t_draft + t_verify(k + 1)),  E(k) = (1 - a^(k+1)) / (1 - a),
using verify and draft times measured on this machine at start-up. k = 0 means
a plain decode step, so when drafts stop landing it falls back to normal
decoding instead of paying for rejected guesses.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Stats:
    target_passes: int = 0
    drafted: int = 0
    accepted: int = 0
    generated: int = 0
    plain_steps: int = 0
    decode_time: float = 0.0  # seconds after the prompt is in the cache
    k_hist: dict = field(default_factory=dict)

    @property
    def acceptance(self) -> float:
        return self.accepted / self.drafted if self.drafted else 0.0

    @property
    def tokens_per_pass(self) -> float:
        return self.generated / self.target_passes if self.target_passes else 0.0


class PromptLookupDrafter:
    """n-gram lookup in the tokens seen so far (prompt + output)."""

    cost_per_token = 0.0

    def __init__(self, max_ngram: int = 3, min_ngram: int = 1):
        self.max_ngram, self.min_ngram = max_ngram, min_ngram

    def start(self, prompt: list[int]):
        pass

    def propose(self, seq: list[int], k: int) -> list[int]:
        if k <= 0:
            return []
        n_seq = len(seq)
        for n in range(self.max_ngram, self.min_ngram - 1, -1):
            if n_seq <= n:
                continue
            tail = seq[-n:]
            # most recent earlier occurrence of the tail
            for start in range(n_seq - n - 1, -1, -1):
                if seq[start:start + n] == tail:
                    follow = seq[start + n:start + n + k]
                    if follow:
                        return follow
                    break
        return []

    def accept(self, seq: list[int], n_kept_drafts: int, drafted: list[int]):
        pass


class DraftModelDrafter:
    """A small model that keeps its own KV cache in step with the output."""

    def __init__(self, model):
        self.m = model
        self.cost_per_token = 0.0
        self._pending: list[int] = []
        self._base = 0

    def start(self, prompt: list[int]):
        self.m.reset()
        # Everything but the last prompt token goes into the cache now; the
        # last one is fed together with the first draft step.
        if len(prompt) > 1:
            self.m.prefill(np.asarray(prompt[:-1], np.int32))
        self._pending = [prompt[-1]]

    def propose(self, seq: list[int], k: int) -> list[int]:
        if k <= 0:
            return []
        self._base = self.m.pos
        out = [int(self.m.next_token(np.asarray(self._pending, np.int32)))]
        for _ in range(k - 1):
            out.append(int(self.m.next_token(np.asarray(out[-1:], np.int32))))
        return out

    def accept(self, seq: list[int], n_kept: int, drafted: list[int]):
        """seq is the full sequence after this step; n_kept drafts matched."""
        k = len(drafted)
        if k == 0:
            # plain step: the new token is pending for the draft model
            self._pending.append(seq[-1])
            return
        # The cache holds pending + drafted[:k-1]. Keep pending + the drafts
        # that matched (up to k-1 of them are in the cache).
        in_cache = min(n_kept, k - 1)
        self.m.truncate(self._base + len(self._pending) + in_cache)
        self._pending = drafted[in_cache:n_kept] + [seq[-1]]


class AdaptiveK:
    def __init__(self, t_decode: float, t_verify: dict[int, float], t_draft: float,
                 k_max: int, a0: float = 0.6, beta: float = 0.3):
        self.t_decode, self.t_verify, self.t_draft = t_decode, t_verify, t_draft
        self.k_max, self.a, self.beta = k_max, a0, beta
        self.since_probe = 0
        # Running counts of accepted drafts and of rejections (the first
        # mismatch that ends a step), started at the prior a0.
        self._acc, self._rej = a0, 1.0 - a0

    def choose(self) -> int:
        best_k, best_rate = 0, 1.0 / self.t_decode
        a = min(self.a, 0.999)
        for k in range(1, self.k_max + 1):
            expected = (1 - a ** (k + 1)) / (1 - a)
            rate = expected / (k * self.t_draft + self.t_verify[k + 1])
            if rate > best_rate:
                best_k, best_rate = k, rate
        if best_k == 0:
            # Keep probing now and then, or a run of bad drafts would turn
            # speculation off for good.
            self.since_probe += 1
            if self.since_probe >= 8:
                self.since_probe = 0
                return 1
        return best_k

    def update(self, drafted: int, accepted: int):
        """A step that drafts k and keeps m is m successes and, if m < k, one
        failure. Estimating a as m / k instead is biased low (at a = 0.8 and
        k = 8 the mean of m / k is about 0.41), which made the policy draft
        too little."""
        if not drafted:
            return
        b = self.beta
        self._acc = (1 - b) * self._acc + b * accepted
        self._rej = (1 - b) * self._rej + b * (1.0 if accepted < drafted else 0.0)
        self.a = self._acc / (self._acc + self._rej)


def measure_costs(target, drafter, prompt: list[int], k_max: int, reps: int = 7):
    """Times one decode step, verify(n) for n = 2..k_max+1, and one draft
    token, each the median of `reps` runs after the prompt is in the cache
    (the cache is rolled back after every run, so the prompt is read once)."""
    p = np.asarray(prompt, np.int32)

    def timed(model, fn):
        model.reset()
        model.prefill(p)
        base = model.pos
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter()
            fn()
            ts.append(time.perf_counter() - t0)
            model.truncate(base)
        return float(np.median(ts))

    t_dec = timed(target, lambda: target.next_token(p[-1:]))
    t_ver = {1: t_dec}
    for n in range(2, k_max + 2):
        t_ver[n] = timed(target, lambda n=n: target.verify(np.resize(p, n)))
    t_draft = 0.0
    if isinstance(drafter, DraftModelDrafter):
        d = drafter.m
        t_draft = timed(d, lambda: d.next_token(p[-1:]))
    target.reset()
    return t_dec, t_ver, t_draft


def greedy(target, prompt: list[int], max_new: int, eos: set[int]) -> tuple[list[int], Stats]:
    st = Stats()
    target.reset()
    if len(prompt) > 1:
        target.prefill(np.asarray(prompt[:-1], np.int32))
    t0 = time.perf_counter()
    tok = int(target.next_token(np.asarray(prompt[-1:], np.int32)))
    out = [tok]
    st.target_passes = 1
    while len(out) < max_new and tok not in eos:
        tok = int(target.next_token(np.asarray([tok], np.int32)))
        out.append(tok)
        st.target_passes += 1
    st.decode_time = time.perf_counter() - t0
    st.generated = len(out)
    return out, st


def speculative(target, drafter, prompt: list[int], max_new: int, eos: set[int],
                k: int | None = None, adaptive: AdaptiveK | None = None) -> tuple[list[int], Stats]:
    """Greedy speculative decoding. Pass a fixed k or an AdaptiveK policy."""
    st = Stats()
    k_cap = target.max_verify - 1
    target.reset()
    if len(prompt) > 1:
        target.prefill(np.asarray(prompt[:-1], np.int32))
    drafter.start(prompt)
    t0 = time.perf_counter()
    seq = list(prompt)
    out: list[int] = []
    last = prompt[-1]  # newest token, not yet in the target's cache
    while len(out) < max_new:
        want = adaptive.choose() if adaptive else k
        want = max(0, min(want, k_cap, max_new - len(out) - 1))
        drafts = drafter.propose(seq, want) if want else []
        base = target.pos
        if drafts:
            checks = target.verify(np.asarray([last] + drafts, np.int32))
            n_ok = 0
            while n_ok < len(drafts) and drafts[n_ok] == int(checks[n_ok]):
                n_ok += 1
            new = drafts[:n_ok] + [int(checks[n_ok])]
            target.truncate(base + 1 + n_ok)
            st.drafted += len(drafts)
            st.accepted += n_ok
            if adaptive:
                adaptive.update(len(drafts), n_ok)
        else:
            new = [int(target.next_token(np.asarray([last], np.int32)))]
            n_ok = 0
            st.plain_steps += 1
        st.target_passes += 1
        st.k_hist[len(drafts)] = st.k_hist.get(len(drafts), 0) + 1
        # stop at EOS inside the accepted tokens
        for i, t in enumerate(new):
            if t in eos or len(out) + i + 1 >= max_new:
                new = new[:i + 1]
                break
        out.extend(new)
        seq.extend(new)
        drafter.accept(seq, min(n_ok, len(new)), drafts)
        last = new[-1]
        if last in eos:
            break
    st.decode_time = time.perf_counter() - t0
    st.generated = len(out)
    return out, st
