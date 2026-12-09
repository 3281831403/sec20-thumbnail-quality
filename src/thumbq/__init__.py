"""Thumbnail encoding tier table.

The tier of a frame is decided from its feature vector by a compact
polynomial model rather than a per-combination row lookup.  Calibration
samples are fit with ordinary least squares on a full degree-two basis,
so the shipped table holds one fixed-size coefficient per basis term:
its size depends on the number of features, never on the number of
calibration rows, and a frame whose exact combination was never seen is
answered by smooth interpolation instead of a nearest-row guess.

Features live in [0, 1]; the basis is evaluated after centering at 0.5.
Serialized layout (all integers big-endian):

    magic   3 bytes  b"TQ2"
    dim     uint8    feature count
    count   uint16   coefficient count (basis size)
    coeff   int16 * count, scale 8192, canonical basis order:
            intercept, z_0 .. z_{d-1}, z_0^2, z_0 z_1, ..., z_{d-1}^2
"""

import struct

_MAGIC = b"TQ2"
_SCALE = 8192
_INT16_MIN = -32768
_INT16_MAX = 32767
_RIDGE = 1e-9


def _terms(dim):
    """Canonical basis term list: () is the intercept, (i,) linear,
    (i, j) with i <= j quadratic."""
    terms = [()]
    for i in range(dim):
        terms.append((i,))
    for i in range(dim):
        for j in range(i, dim):
            terms.append((i, j))
    return terms


def _features(vector, terms):
    centered = [float(value) - 0.5 for value in vector]
    row = []
    for term in terms:
        if not term:
            row.append(1.0)
        elif len(term) == 1:
            row.append(centered[term[0]])
        else:
            i, j = term
            row.append(centered[i] * centered[j])
    return row


def _solve(a, b):
    """Gaussian elimination with partial pivoting."""
    n = len(b)
    matrix = [list(a[i]) + [b[i]] for i in range(n)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(matrix[r][col]))
        if matrix[pivot][col] == 0.0:
            raise ValueError("singular calibration design")
        matrix[col], matrix[pivot] = matrix[pivot], matrix[col]
        pivot_value = matrix[col][col]
        for row in range(col + 1, n):
            factor = matrix[row][col] / pivot_value
            if factor:
                for c in range(col, n + 1):
                    matrix[row][c] -= factor * matrix[col][c]
    weights = [0.0] * n
    for i in range(n - 1, -1, -1):
        residual = matrix[i][n] - sum(
            matrix[i][j] * weights[j] for j in range(i + 1, n)
        )
        weights[i] = residual / matrix[i][i]
    return weights


def fit(samples):
    if not samples:
        return {"dim": 0, "terms": [], "weights": [], "fallback": 0.0}
    dim = len(samples[0]["x"])
    terms = _terms(dim)
    width = len(terms)

    # Normal equations A^T A w = A^T y, accumulated directly so the cost
    # never depends on how many calibration rows were registered.
    ata = [[0.0] * width for _ in range(width)]
    atb = [0.0] * width
    for item in samples:
        row = _features(item["x"], terms)
        target = float(item["y"])
        for i in range(width):
            ri = row[i]
            atb[i] += ri * target
            for j in range(i, width):
                ata[i][j] += ri * row[j]
    for i in range(width):
        for j in range(i):
            ata[i][j] = ata[j][i]

    # Tiny ridge keeps the system solvable when a feature carries no
    # variance in a corpus (e.g. bimodal columns make z^2 constant).
    diagonal_scale = max(1.0, max(ata[i][i] for i in range(width)))
    for i in range(width):
        ata[i][i] += _RIDGE * diagonal_scale

    weights = _solve(ata, atb)
    return {
        "dim": dim,
        "terms": terms,
        "weights": weights,
        "fallback": weights[0],
    }


def score(model, queries):
    terms = model["terms"]
    weights = model["weights"]
    if not terms:
        return [float(model["fallback"]) for _ in queries]
    out = []
    for vector in queries:
        row = _features(vector, terms)
        value = 0.0
        for coefficient, feature in zip(weights, row):
            value += coefficient * feature
        out.append(value)
    return out


def serialize(model):
    dim = model["dim"]
    weights = model["weights"]
    head = _MAGIC + struct.pack(">BH", dim, len(weights))
    packed = []
    for coefficient in weights:
        raw = int(round(coefficient * _SCALE))
        if raw < _INT16_MIN:
            raw = _INT16_MIN
        elif raw > _INT16_MAX:
            raw = _INT16_MAX
        packed.append(struct.pack(">h", raw))
    return head + b"".join(packed)


def deserialize(data):
    if len(data) < 6 or data[:3] != _MAGIC:
        raise ValueError("unsupported table format")
    dim, count = struct.unpack(">BH", data[3:6])
    if len(data) != 6 + 2 * count:
        raise ValueError("truncated table payload")
    weights = [
        struct.unpack(">h", data[6 + 2 * i:8 + 2 * i])[0] / float(_SCALE)
        for i in range(count)
    ]
    terms = _terms(dim)
    if count and len(terms) != count:
        raise ValueError("coefficient count does not match feature dim")
    return {
        "dim": dim,
        "terms": terms,
        "weights": weights,
        "fallback": weights[0] if weights else 0.0,
    }
