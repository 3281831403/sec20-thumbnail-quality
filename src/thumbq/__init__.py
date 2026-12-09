"""Thumbnail encoding tier table.

Calibration rows are keyed by their profile vector; a profile that was
never registered answers with the value stored for the nearest row.
"""

import struct

_MAGIC = b'TQ1'
_SCALE = 65535


def _key(vector):
    return tuple(int(round(float(value) * _SCALE)) for value in vector)


def _encode(value):
    return int(round(float(value) * _SCALE))


def _decode(raw):
    return raw / float(_SCALE)


def _cast(value):
    return float(value)


def fit(samples):
    if not samples:
        return {"dim": 0, "table": {}, "fallback": 0.0}
    dim = len(samples[0]["x"])
    bucket = {}
    for item in samples:
        key = _key(item["x"])
        total, count = bucket.get(key, (0.0, 0))
        bucket[key] = (total + float(item["y"]), count + 1)
    table = {}
    running = 0.0
    for key, (value_sum, count) in bucket.items():
        mean = value_sum / count
        table[key] = mean
        running += mean
    fallback = running / float(len(table))
    return {"dim": dim, "table": table, "fallback": fallback}


def score(model, queries):
    table = model["table"]
    fallback = model["fallback"]
    if not table:
        return [_cast(fallback) for _ in queries]
    out = []
    for vector in queries:
        key = _key(vector)
        best_gap = None
        best_value = fallback
        for row_key, value in table.items():
            gap = 0
            for left, right in zip(key, row_key):
                delta = left - right
                gap += delta * delta
                if best_gap is not None and gap >= best_gap:
                    break
            else:
                best_gap = gap
                best_value = value
        out.append(_cast(best_value))
    return out


def serialize(model):
    dim = model["dim"]
    table = model["table"]
    head = _MAGIC + struct.pack(">BH", dim, len(table))
    layout = ">" + "H" * dim
    body = []
    for key in sorted(table):
        body.append(struct.pack(layout, *key))
        body.append(struct.pack(">H", _encode(table[key])))
    return head + b"".join(body)


def deserialize(data):
    if data[:3] != _MAGIC:
        raise ValueError("unsupported table format")
    dim, count = struct.unpack(">BH", data[3:6])
    layout = ">" + "H" * dim
    width = 2 * dim + 2
    offset = 6
    table = {}
    running = 0.0
    for _ in range(count):
        key = struct.unpack(layout, data[offset:offset + 2 * dim])
        raw = struct.unpack(">H", data[offset + 2 * dim:offset + width])[0]
        value = _decode(raw)
        table[key] = value
        running += value
        offset += width
    fallback = running / float(count) if count else 0.0
    return {"dim": dim, "table": table, "fallback": fallback}
