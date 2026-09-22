
from __future__ import annotations

from dataclasses import dataclass
import heapq
from typing import Optional

import numpy as np
import pandas as pd

@dataclass
class _Node:
    key: tuple[float, int]
    low: float
    high: float
    zone_id: int
    priority: float
    left: Optional['_Node'] = None
    right: Optional['_Node'] = None
    max_high: float = float('-inf')

    def __post_init__(self):
        self.max_high = self.high


def _pull(n: Optional[_Node]) -> None:
    if n is None:
        return
    n.max_high = max(n.high,
                     n.left.max_high if n.left else float('-inf'),
                     n.right.max_high if n.right else float('-inf'))


def _rotate_right(y: _Node) -> _Node:
    x = y.left; y.left = x.right; x.right = y
    _pull(y); _pull(x); return x


def _rotate_left(x: _Node) -> _Node:
    y = x.right; x.right = y.left; y.left = x
    _pull(x); _pull(y); return y


def _insert(root: Optional[_Node], node: _Node) -> _Node:
    if root is None:
        return node
    if node.key < root.key:
        root.left = _insert(root.left, node)
        if root.left.priority < root.priority:
            root = _rotate_right(root)
    else:
        root.right = _insert(root.right, node)
        if root.right.priority < root.priority:
            root = _rotate_left(root)
    _pull(root)
    return root


def _query(root: Optional[_Node], qlo: float, qhi: float, out: list[int]) -> None:
    if root is None or root.max_high < qlo:
        return
    if root.left is not None:
        _query(root.left, qlo, qhi, out)
    if root.low <= qhi and root.high >= qlo:
        out.append(root.zone_id)
    if root.key[0] <= qhi and root.right is not None:
        _query(root.right, qlo, qhi, out)


def annotate_zone_retests_fast(bars: pd.DataFrame, zones: pd.DataFrame, max_retests_per_zone: int = 8) -> pd.DataFrame:
    if bars.empty or zones.empty:
        return pd.DataFrame()
    b = bars.copy()
    b['timestamp'] = pd.to_datetime(b['timestamp'], utc=True, errors='raise')
    b = b.sort_values('timestamp').reset_index(drop=True)
    z = zones.copy()
    z['created_at'] = pd.to_datetime(z['created_at'], utc=True, errors='raise')
    z = z.sort_values('created_at').reset_index(drop=True)
    z['zone_id'] = np.arange(len(z), dtype=int)

    bar_ts = b['timestamp'].to_numpy()
    highs = pd.to_numeric(b['high'], errors='coerce').to_numpy(float)
    lows = pd.to_numeric(b['low'], errors='coerce').to_numpy(float)
    closes = pd.to_numeric(b['close'], errors='coerce').to_numpy(float)
    z_created = z['created_at'].to_numpy()

    created_idx = 0
    root: Optional[_Node] = None
    priority = 0
    touch_counts = np.zeros(len(z), dtype=np.int16)
    rows: list[dict] = []

    for i in range(len(b)):
        ts = bar_ts[i]
        while created_idx < len(z) and z_created[created_idx] < ts:
            zz = z.iloc[created_idx]
            lo, hi = sorted((float(zz['proximal']), float(zz['distal'])))
            # deterministic pseudo-priority from zone id; heap-free and stable
            priority = ((created_idx * 1103515245 + 12345) & 0x7fffffff)
            node = _Node((lo, int(zz['zone_id'])), lo, hi, int(zz['zone_id']), float(priority))
            root = _insert(root, node)
            created_idx += 1

        if not np.isfinite(highs[i]) or not np.isfinite(lows[i]):
            continue
        hits: list[int] = []
        _query(root, float(lows[i]), float(highs[i]), hits)
        if not hits:
            continue
        hits.sort()
        for zone_id in hits:
            if touch_counts[zone_id] >= max_retests_per_zone:
                continue
            zz = z.iloc[zone_id]
            lo, hi = sorted((float(zz['proximal']), float(zz['distal'])))
            ztype = str(zz['zone_type'])
            close = closes[i]
            rejection = (close > hi) if ztype == 'demand' else (close < lo)
            invalidated = (close < lo) if ztype == 'demand' else (close > hi)
            touch_counts[zone_id] += 1
            rows.append({
                'timestamp': b.iloc[i]['timestamp'],
                'zone_id': int(zone_id),
                'zone_type': ztype,
                'zone_strength': str(zz.get('strength', 'unknown')),
                'zone_evidence_score': float(zz.get('evidence_score', np.nan)),
                'retest_number': int(touch_counts[zone_id]),
                'zone_fresh_before_retest': bool(zz.get('fresh', False)) and touch_counts[zone_id] == 1,
                'in_zone': True,
                'rejection_after_touch': bool(rejection),
                'zone_invalidated_at_bar': bool(invalidated),
            })
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(['timestamp','zone_id']).reset_index(drop=True)
