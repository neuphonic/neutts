"""MT19937-64 (std::mt19937_64) replica for NativeDraws-compatible RNG.

C++ reference: std::mt19937_64 seeded with uint64 seed; unit(g) = g() / 2^64.
eps(): Box-Muller pairs using unit() draws (u = 2*unit-1 each).
q():   v = -log(1 - unit(gc_)) rejection (v>0 always true in practice).
refgap_q delegates to q() with the MAIN generator (g_), step=-1 ignored... in
C++ NativeDraws::refgap_q calls q(-1, ...) which uses gc_ (separate stream
seeded seed ^ 0x9E3779B97F4A7C15).
"""

import math

MASK64 = (1 << 64) - 1
NN = 312
MM = 156
MATRIX_A = 0xB5026F5AA96619E9
UM = 0xFFFFFFFF80000000  # upper 33 bits
LM = 0x7FFFFFFF  # lower 31 bits


class MT19937_64:
    def __init__(self, seed):
        self.state = [0] * NN
        self.state[0] = seed & MASK64
        for i in range(1, NN):
            prev = self.state[i - 1]
            self.state[i] = (6364136223846793005 * (prev ^ (prev >> 62)) + i) & MASK64
        self.idx = NN

    def _twist(self):
        for i in range(NN):
            x = (self.state[i] & UM) | (self.state[(i + 1) % NN] & LM)
            xA = x >> 1
            if x & 1:
                xA ^= MATRIX_A
            self.state[i] = self.state[(i + MM) % NN] ^ xA
        self.idx = 0

    def next(self):
        if self.idx >= NN:
            self._twist()
        y = self.state[self.idx]
        self.idx += 1
        # MSVC STL mt19937_64 tempering: t=37, c=0xFFF7EEE000000000
        # (MSVC <random> line 5606-5607; differs from canonical MT19937-64
        # t=14/c=0x94D049BB133111EB). Verified bit-exact vs MSVC C++.
        y ^= (y >> 29) & 0x5555555555555555
        y ^= (y << 17) & 0x71D67FFFEDA60000
        y ^= (y << 37) & 0xFFF7EEE000000000
        y ^= y >> 43
        return y & MASK64

    def unit(self):
        # C++: (float)g() / 18446744073709551616.0f — uint64->float32 rounding
        # FIRST (24-bit mantissa), then exact power-of-two scaling. Emulate with
        # numpy float32 conversion (round-to-nearest) for bit-exact draws.
        import numpy as _np

        return float(_np.float32(self.next()) / _np.float32(18446744073709551616.0))


class NativeDrawsReplica:
    """Mirrors minitts::NativeDraws (g_ for eps, gc_ for q)."""

    def __init__(self, seed):
        self.g = MT19937_64(seed & MASK64)
        self.gc = MT19937_64((seed ^ 0x9E3779B97F4A7C15) & MASK64)

    def eps(self, n):
        out = [0.0] * n
        i = 0
        while i < n:
            while True:
                u = 2.0 * self.g.unit() - 1.0
                v = 2.0 * self.g.unit() - 1.0
                s = u * u + v * v
                if not (s > 1.0 or s == 0.0):
                    break
            f = math.sqrt(-2.0 * math.log(s) / s)
            out[i] = u * f
            if i + 1 < n:
                out[i + 1] = v * f
            i += 2
        return out

    def q(self, n, stream="gc"):
        gen = self.gc if stream == "gc" else self.g
        out = [0.0] * n
        for i in range(n):
            while True:
                v = -math.log(1.0 - gen.unit())
                if v > 0.0:
                    break
            out[i] = v
        return out

    def refgap_q(self, n):
        # C++: refgap_q -> q(-1, out, n) which uses gc_
        return self.q(n, stream="gc")


def gumbel_argmax(logits, q):
    """Mirror of draw(): argmax_i p_i / q_i over allowed (all here)."""
    import math as _m

    mx = max(logits)
    best, bv = -1, -1.0
    for i, lg in enumerate(logits):
        p = _m.exp(lg - mx)
        r = p / q[i]
        if best < 0 or r > bv:
            best, bv = i, r
    return best
