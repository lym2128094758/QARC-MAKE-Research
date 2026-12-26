"""Independent direct-edge reverse enumeration and scalar outcome reconstruction."""
from collections import Counter
from itertools import combinations


def enumerate_l0(graph, values, query, tau, scale, saved_edits=None, exhaust=False):
    query = tuple(query)
    background = (tuple(max(0, int(v)-tau) for v in values),
                  tuple(min(scale, int(v)+tau) for v in values))
    reversed_rows = [(v, [(c, int(w*scale)) for c, w in graph.outgoing[v]])
                     for v in reversed(graph.order)]

    def feasible(released):
        lo, hi = list(background[0]), list(background[1])
        for v in query:
            if v in released:
                lo[v], hi[v] = 0, scale
            else:
                lo[v] = hi[v] = int(values[v])
        # Propagate the minimum required parent score, using original edges only.
        for p, children in reversed_rows:
            for c, offset in children:
                lo[p] = max(lo[p], lo[c]-offset)
            if lo[p] > hi[p]:
                return False
        return True

    tested, optimal = 0, None
    for size in range(len(query)+1):
        found = []
        for released in combinations(query, size):
            tested += 1
            if feasible(released):
                found.append(released)
                if not exhaust:
                    break
        if found:
            optimal = size
            break
    witness = feasible(saved_edits) if saved_edits is not None else None
    return optimal, tested, witness


def reconstruct(rows):
    """A separate Python pass derives denominators and transitions from raw L0 records."""
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate identity in a cell")
    counts = Counter()
    for r in rows:
        if r["status"] != "evaluated":
            continue
        counts["N"] += 1
        joint = r["l0"]
        counts["joint_infeasible"] += joint is None
        if any(x is None or x > 1 for x in r["single"]):
            continue
        counts["D"] += 1
        counts["conditional_joint_infeasible"] += joint is None
        counts["K"] += joint is None or joint > 1
    return {k: counts[k] for k in ("N", "D", "K", "joint_infeasible", "conditional_joint_infeasible")}


def contingency(new, old):
    def event(row):
        if row["status"] != "evaluated":
            return None
        if any(x is None or x > 1 for x in row["single"]):
            return -1
        return int(row["l0"] is None or row["l0"] > 1)

    states = {}
    for a, b in zip(new, old, strict=True):
        if a["id"] != b["id"] or a["id"] in states:
            raise ValueError("Wrong paired identity or duplicate")
        states[a["id"]] = (event(a), event(b))
    counts = Counter(v for v in states.values() if None not in v)
    return {
        "paired_images": sum(counts.values()),
        "common_D": sum(counts[a, b] for a in (0, 1) for b in (0, 1)),
        "new_D_enter": counts[0, -1]+counts[1, -1],
        "old_D_exit": counts[-1, 0]+counts[-1, 1],
        "events_among_enters": counts[1, -1],
        "events_among_exits": counts[-1, 1],
        "common_transitions": {f"{b}{a}": counts[a, b] for a in (0, 1) for b in (0, 1)},
    }
