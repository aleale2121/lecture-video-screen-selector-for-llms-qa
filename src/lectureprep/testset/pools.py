from collections import defaultdict

from lectureprep.testset.cleaning import edge_screen, is_reference


def target_lines(candidate: dict, kind: str) -> list[str]:
    if kind in ("equation", "code"):
        kinds = dict(zip(candidate["shown_only"], candidate["shown_only_types"], strict=True))
        return [line for line in candidate["usable_lines"] if kinds[line] == kind]
    # A figure with no full statement on it is asked about through its labels.
    return candidate["usable_lines"] or candidate["shown_only"]


def shown_only_pools(candidates: list[dict]) -> dict[str, list[dict]]:
    pools: dict[str, list[dict]] = defaultdict(list)
    for candidate in candidates:
        kind = candidate["content_type_guess"]
        pools[kind].append({**candidate, "target_lines": target_lines(candidate, kind)})
    return pools


def speech_check_pool(candidates: list[dict]) -> list[dict]:
    pool = []
    for candidate in candidates:
        lines = [line for line in candidate["spoken_lines"] if not is_reference(line)]
        if lines and not edge_screen(candidate):
            pool.append({**candidate, "target_lines": lines})
    return pool
