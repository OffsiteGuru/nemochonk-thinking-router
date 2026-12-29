#!/usr/bin/env python3
"""Expanded 4-tier strictly disjoint prompt suite (400 train / 100 eval) for training & evaluating
the NemoChonk dynamic thinking router (`none` / `minimal` / `low` / `high`).

Combines the 240 train / 60 eval prompts from `lora-training/prompts.py` with 160 new train / 40 new eval
genuinely harder tasks designed to expose real accuracy boundaries between:
  - Tier 0 (`none`):    casual, JSON, simple tools, standard algorithms
  - Tier 1 (`minimal`): moderate math/code, reasoned tools
  - Tier 2 (`low`):     hard multi-step arithmetic/algebra, logic/constraint puzzles, tricky DP/graph code
  - Tier 3 (`high`):    adversarial multi-constraint puzzles, subtle concurrency/bug diagnosis, deep system design
"""
from __future__ import annotations

import math
import random
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lora-training"))
from prompts import TOOLS_CATALOG, Task, build_datasets as build_base_datasets, verify_response as base_verify  # noqa: E402


# ---------------------------------------------------------------------------
# A. HARD MULTI-STEP MATH & NUMBER THEORY (50 train / 12 eval)
#    (Designed so 1-shot direct `none` often slips while `minimal`/`low`/`high` nails it)
# ---------------------------------------------------------------------------
def _make_hard_math(split: str, count: int, seed: int) -> List[Task]:
    rng = random.Random(seed)
    tasks: List[Task] = []
    for i in range(count):
        kind = i % 5
        if kind == 0:
            # 3-digit x 3-digit minus 2-digit x 2-digit
            a = rng.randint(137, 893)
            b = rng.randint(123, 789)
            c = rng.randint(23, 89)
            d = rng.randint(19, 77)
            ans = a * b - c * d
            prompt = f"Compute ({a} * {b}) - ({c} * {d}). End your response with `Answer: <integer>`."
        elif kind == 1:
            # 2x2 integer linear system: a1*x + b1*y = c1, a2*x + b2*y = c2 -> find x + y
            while True:
                a1, b1 = rng.randint(2, 9), rng.randint(2, 9)
                a2, b2 = rng.randint(2, 9), rng.randint(2, 9)
                if a1 * b2 - a2 * b1 != 0:
                    break
            x = rng.randint(4, 23)
            y = rng.randint(5, 27)
            c1 = a1 * x + b1 * y
            c2 = a2 * x + b2 * y
            ans = x + y
            prompt = (
                f"Solve the system of equations:\n"
                f"  {a1}x + {b1}y = {c1}\n"
                f"  {a2}x + {b2}y = {c2}\n"
                f"What is the value of x + y? End with `Answer: <integer>`."
            )
        elif kind == 2:
            # Multi-step modular arithmetic + power sum
            p1, p2 = rng.randint(3, 9), rng.randint(3, 9)
            e1, e2 = rng.randint(11, 23), rng.randint(9, 19)
            mod = rng.choice([29, 31, 37, 41, 43])
            ans = (pow(p1, e1, mod) + pow(p2, e2, mod)) % mod
            prompt = f"Compute ({p1}^{e1} + {p2}^{e2}) mod {mod}. End with `Answer: <integer>`."
        elif kind == 3:
            # Inclusion-exclusion count in 1..N divisible by a or b but not c
            N = rng.randint(400, 1200)
            a, b, c = rng.choice([(3, 5, 7), (4, 6, 5), (3, 7, 5), (5, 8, 3), (6, 9, 4)])
            ans = sum(1 for k in range(1, N + 1) if (k % a == 0 or k % b == 0) and (k % c != 0))
            prompt = (
                f"How many integers from 1 to {N} inclusive are divisible by {a} or {b}, "
                f"but NOT divisible by {c}? End with `Answer: <integer>`."
            )
        else:
            # Compound rate / tank / scheduling multi-step word problem
            n_srv = rng.randint(4, 9)
            rate = rng.randint(17, 39)
            h1 = rng.randint(3, 7)
            dropped = rng.randint(1, n_srv - 2)
            h2 = rng.randint(4, 9)
            bonus = rng.randint(115, 485)
            ans = n_srv * rate * h1 + (n_srv - dropped) * rate * h2 - bonus
            prompt = (
                f"A cluster of {n_srv} identical nodes each processes {rate} tasks/hour for {h1} hours. "
                f"Then {dropped} nodes go offline for maintenance, and the remaining nodes run at the same per-node rate "
                f"for {h2} more hours. If {bonus} tasks failed validation and must be subtracted, how many valid tasks "
                f"were completed in total? End with `Answer: <integer>`."
            )
        tasks.append(Task(
            id=f"hmath_{split}_{i:03d}",
            split=split,
            category="hard_math",
            messages=[{"role": "user", "content": prompt}],
            minimal_should_think=True,
            meta={"answer": ans},
        ))
    return tasks


# ---------------------------------------------------------------------------
# B. LOGIC, EXACT COUNTING & MULTI-CONSTRAINT PUZZLES (40 train / 10 eval)
# ---------------------------------------------------------------------------
def _make_logic_puzzles(split: str, count: int, seed: int) -> List[Task]:
    rng = random.Random(seed)
    tasks: List[Task] = []
    words_tr = [
        "strawberry", "mississippi", "bookkeeper", "accommodation", "committee",
        "entrepreneurship", "subterranean", "cryptocurrency", "microarchitecture", "telecommunication",
        "unquestionably", "multiprocessing", "characteristic", "counterintuitive", "acknowledgement",
        "synchronization", "implementation", "infrastructure", "troubleshooting", "observability",
    ]
    words_ev = [
        "blueberry", "tennessee", "assessment", "parallelism", "interoperability",
        "microcontroller", "recommendation", "disproportionate", "configuration", "virtualization",
    ]
    wpool = words_tr if split == "train" else words_ev

    for i in range(count):
        kind = i % 4
        if kind == 0:
            # Exact letter frequency across 3 concatenated words (classic no-think trap!)
            ws = rng.sample(wpool, 3)
            joined = " ".join(ws)
            ch = rng.choice(["r", "e", "s", "t", "i", "n", "c"])
            ans = joined.lower().count(ch)
            prompt = (
                f"Count the exact number of times the letter '{ch}' (case-insensitive) appears in the phrase:\n"
                f"\"{joined}\"\nEnd your response with `Answer: <integer>`."
            )
            tasks.append(Task(f"logic_{split}_{i:03d}", split, "logic", [{"role": "user", "content": prompt}], tools=None, minimal_should_think=True, meta={"answer": ans}))
        elif kind == 1:
            # 5-person ordering puzzle with exact position question
            names = rng.sample(["Alex", "Blake", "Casey", "Dana", "Eli", "Fran", "Gabe", "Hana"], 5)
            # True order 1..5 is names[0], names[1], names[2], names[3], names[4]
            a, b, c, d, e = names
            target_pos = rng.choice([2, 3, 4])
            target_name = names[target_pos - 1]
            clues = [
                f"{a} finishes immediately before {b}.",
                f"{e} finishes last (5th).",
                f"{c} finishes somewhere between {b} and {d}.",
                f"{d} is not 1st and finishes right before {e}.",
            ]
            rng.shuffle(clues)
            prompt = (
                f"Five runners ({', '.join(sorted(names))}) finish a race in positions 1st through 5th with no ties:\n"
                + "\n".join(f"- {cl}" for cl in clues)
                + f"\nWho finishes in position #{target_pos}? End with `Answer: <Name>`."
            )
            tasks.append(Task(f"logic_{split}_{i:03d}", split, "logic", [{"role": "user", "content": prompt}], tools=None, minimal_should_think=True, meta={"answer_str": target_name.lower()}))
        elif kind == 2:
            # Modular clock / calendar day-of-week shift
            days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
            start_idx = rng.randint(0, 6)
            delta = rng.randint(100, 999)
            direction = rng.choice(["after", "before"])
            end_idx = (start_idx + delta) % 7 if direction == "after" else (start_idx - delta) % 7
            prompt = (
                f"If today is {days[start_idx]}, what day of the week is {delta} days {direction} today? "
                f"End with `Answer: <Day>`."
            )
            tasks.append(Task(f"logic_{split}_{i:03d}", split, "logic", [{"role": "user", "content": prompt}], tools=None, minimal_should_think=True, meta={"answer_str": days[end_idx].lower()}))
        else:
            # Multi-step state machine trace (small register program)
            x, y = rng.randint(2, 9), rng.randint(3, 11)
            ops = []
            cx, cy = x, y
            for step in range(5):
                op = rng.choice(["add_xy", "mul_x", "sub_yx", "swap", "mod_y"])
                if op == "add_xy":
                    cx = cx + cy
                    ops.append("x = x + y")
                elif op == "mul_x":
                    k = rng.randint(2, 3)
                    cx = cx * k
                    ops.append(f"x = x * {k}")
                elif op == "sub_yx":
                    cy = cy - (cx % 7)
                    ops.append("y = y - (x mod 7)")
                elif op == "swap":
                    cx, cy = cy, cx
                    ops.append("swap(x, y)")
                else:
                    cy = cy + 5
                    ops.append("y = y + 5")
            ans = cx * 2 + cy
            prompt = (
                f"Start with x = {x}, y = {y}. Execute these steps in order:\n"
                + "\n".join(f"{idx+1}. {o}" for idx, o in enumerate(ops))
                + "\nWhat is 2*x + y at the end? End with `Answer: <integer>`."
            )
            tasks.append(Task(f"logic_{split}_{i:03d}", split, "logic", [{"role": "user", "content": prompt}], tools=None, minimal_should_think=True, meta={"answer": ans}))
    return tasks


# ---------------------------------------------------------------------------
# C. HARD ALGORITHMIC CODING & SUBTLE BUG-FIXING (30 train / 8 eval)
# ---------------------------------------------------------------------------
_HARD_CODE_TRAIN = [
    ("wildcard_match", "Implement glob wildcard matching where '?' matches any single char and '*' matches any sequence (including empty). Must be O(len(s)*len(p)).",
     "assert wildcard_match('aa','a') is False\nassert wildcard_match('aa','*') is True\nassert wildcard_match('adceb','*a*b') is True\nassert wildcard_match('acdcb','a*c?b') is False\nassert wildcard_match('','***') is True"),
    ("regex_match", "Implement regex matching supporting '.' (any single char) and '*' (zero or more of preceding element), full-string match.",
     "assert regex_match('aa','a') is False\nassert regex_match('aa','a*') is True\nassert regex_match('ab','.*') is True\nassert regex_match('aab','c*a*b') is True\nassert regex_match('mississippi','mis*is*p*.') is False"),
    ("min_window_substr", "Return shortest substring of s containing all characters of t (with multiplicity), or '' if impossible.",
     "assert min_window_substr('ADOBECODEBANC','ABC') == 'BANC'\nassert min_window_substr('a','aa') == ''\nassert min_window_substr('aa','aa') == 'aa'"),
    ("largest_rect_hist", "Given bar heights list (non-negative ints), return area of largest rectangle in histogram in O(n).",
     "assert largest_rect_hist([2,1,5,6,2,3]) == 10\nassert largest_rect_hist([2,4]) == 4\nassert largest_rect_hist([0,0,0]) == 0\nassert largest_rect_hist([]) == 0"),
    ("trap_rain_water", "Given elevation map list of non-negative ints, return total trapped rainwater.",
     "assert trap_rain_water([0,1,0,2,1,0,1,3,2,1,2,1]) == 6\nassert trap_rain_water([4,2,0,3,2,5]) == 9\nassert trap_rain_water([1,2]) == 0"),
    ("word_ladder_len", "Return length (number of words) of shortest transformation from begin to end changing 1 char at a time using words in word_list, or 0 if impossible.",
     "assert word_ladder_len('hit','cog',['hot','dot','dog','lot','log','cog']) == 5\nassert word_ladder_len('hit','cog',['hot','dot','dog','lot','log']) == 0"),
    ("median_two_sorted", "Return median (float) of two sorted integer lists a and b in O(log(min(m,n))).",
     "assert median_two_sorted([1,3],[2]) == 2.0\nassert median_two_sorted([1,2],[3,4]) == 2.5\nassert median_two_sorted([],[1]) == 1.0"),
    ("alien_order", "Given sorted alien dictionary words, return a valid character ordering string containing all unique chars, or '' if invalid/cyclic (e.g. ['abc','ab'] is invalid).",
     "assert alien_order(['wrt','wrf','er','ett','rftt']) == 'wertf'\nassert alien_order(['z','x','z']) == ''\nassert alien_order(['abc','ab']) == ''"),
    ("burst_balloons_max", "Given balloon values nums, bursting i gives nums[i-1]*nums[i]*nums[i+1] (boundary=1). Return max coins.",
     "assert burst_balloons_max([3,1,5,8]) == 167\nassert burst_balloons_max([1,5]) == 10\nassert burst_balloons_max([]) == 0"),
    ("count_smaller_right", "For each nums[i], return count of elements to its right strictly smaller than nums[i] (O(n log n)).",
     "assert count_smaller_right([5,2,6,1]) == [2,1,1,0]\nassert count_smaller_right([-1,-1]) == [0,0]\nassert count_smaller_right([]) == []"),
    ("eval_basic_calc", "Evaluate arithmetic string with ints, +, -, *, /, unary minus, parentheses, and spaces (integer division truncating toward zero; do NOT use eval()).",
     "assert eval_basic_calc('3 + 2 * 2') == 7\nassert eval_basic_calc(' (1+(4+5+2)-3)+(6+8) ') == 23\nassert eval_basic_calc('-3 * (2 - 5) + 7 / -2') == 6"),
    ("longest_valid_parens", "Return length of longest valid well-formed parentheses substring of s.",
     "assert longest_valid_parens('(()') == 2\nassert longest_valid_parens(')()())') == 4\nassert longest_valid_parens('()(()') == 2\nassert longest_valid_parens('') == 0"),
    ("max_profit_k_txns", "Given max transactions k and daily stock prices list, return maximum profit (at most 1 stock held at a time).",
     "assert max_profit_k_txns(2, [3,2,6,5,0,3]) == 7\nassert max_profit_k_txns(2, [2,4,1]) == 2\nassert max_profit_k_txns(0, [1,5]) == 0"),
    ("serialize_bst_roundtrip", "Write `bst_values_after_delete(vals, delete_key)` that builds a BST by inserting vals in order, deletes delete_key (if present), and returns in-order traversal list.",
     "assert bst_values_after_delete([5,3,6,2,4,7], 3) == [2,4,5,6,7]\nassert bst_values_after_delete([5,3,6,2,4,7], 5) == [2,3,4,6,7]\nassert bst_values_after_delete([5], 5) == []"),
    ("min_cost_connect_points", "Given 2D points [(x,y),...], return minimum Manhattan-distance MST total cost.",
     "assert min_cost_connect_points([(0,0),(2,2),(3,10),(5,2),(7,0)]) == 20\nassert min_cost_connect_points([(3,12),(-2,5),(-4,1)]) == 18"),
    ("schedule_courses_max", "Given courses [(duration, last_day), ...], return maximum number of courses that can be taken starting at day 0.",
     "assert schedule_courses_max([(100,200),(200,1300),(1000,1250),(2000,3200)]) == 3\nassert schedule_courses_max([(3,2),(4,3)]) == 0"),
    ("k_empty_slots_check", "Given distinct ints `nums` and `k`, return length of longest contiguous subarray where max - min <= k.",
     "assert k_empty_slots_check([8,2,4,7], 4) == 2\nassert k_empty_slots_check([10,1,2,4,7,2], 5) == 4\nassert k_empty_slots_check([4,2,2,2,4,4,2,2], 0) == 3"),
    ("min_cut_palindrome", "Return minimum cuts needed to partition string s into palindromic substrings.",
     "assert min_cut_palindrome('aab') == 1\nassert min_cut_palindrome('a') == 0\nassert min_cut_palindrome('abccba') == 0\nassert min_cut_palindrome('ab') == 1"),
    ("distinct_subsequences", "Return number of distinct subsequences of s that equal t.",
     "assert distinct_subsequences('rabbbit','rabbit') == 3\nassert distinct_subsequences('babgbag','bag') == 5\nassert distinct_subsequences('','a') == 0"),
    ("max_points_on_line", "Given 2D integer points [(x,y),...], return max number of points lying on the same straight line.",
     "assert max_points_on_line([(1,1),(2,2),(3,3)]) == 3\nassert max_points_on_line([(1,1),(3,2),(5,3),(4,1),(2,3),(1,4)]) == 4\nassert max_points_on_line([]) == 0"),
    ("critical_connections", "Given undirected graph n nodes (0..n-1) and edges [(u,v),...], return sorted list of bridge edges (each edge as sorted tuple (min,max)).",
     "assert critical_connections(4, [(0,1),(1,2),(2,0),(1,3)]) == [(1,3)]\nassert critical_connections(2, [(0,1)]) == [(0,1)]"),
    ("n_queens_count", "Return number of distinct valid N-Queens solutions for board size n (1 <= n <= 10).",
     "assert n_queens_count(1) == 1\nassert n_queens_count(4) == 2\nassert n_queens_count(8) == 92"),
    ("sudoku_is_solvable", "Given 9x9 list of lists (0 for empty, 1-9 filled), return True iff a valid Sudoku solution exists.",
     "b=[[5,3,0,0,7,0,0,0,0],[6,0,0,1,9,5,0,0,0],[0,9,8,0,0,0,0,6,0],[8,0,0,0,6,0,0,0,3],[4,0,0,8,0,3,0,0,1],[7,0,0,0,2,0,0,0,6],[0,6,0,0,0,0,2,8,0],[0,0,0,4,1,9,0,0,5],[0,0,0,0,8,0,0,7,9]]\nassert sudoku_is_solvable(b) is True\nb[0][1]=5\nassert sudoku_is_solvable(b) is False"),
    ("reconstruct_itinerary", "Given directed flight tickets [(src,dst),...] starting at 'JFK', return lexicographically smallest Eulerian path using all tickets once.",
     "assert reconstruct_itinerary([('MUC','LHR'),('JFK','MUC'),('SFO','SJC'),('LHR','SFO')]) == ['JFK','MUC','LHR','SFO','SJC']\nassert reconstruct_itinerary([('JFK','SFO'),('JFK','ATL'),('SFO','ATL'),('ATL','JFK'),('ATL','SFO')]) == ['JFK','ATL','JFK','SFO','ATL','SFO']"),
    ("skyline_keypoints", "Given buildings [(left, right, height), ...], return skyline key points [(x, y), ...] with no consecutive duplicate heights.",
     "assert skyline_keypoints([(2,9,10),(3,7,15),(5,12,12),(15,20,10),(19,24,8)]) == [(2,10),(3,15),(7,12),(12,0),(15,10),(20,8),(24,0)]"),
    ("shortest_superstring_len", "Given list of strings (none a substring of another, len<=8), return length of shortest string containing every string as a substring.",
     "assert shortest_superstring_len(['alex','loves','leetcode']) == 17\nassert shortest_superstring_len(['catg','ctaagt','gcta','ttca','atgcatc']) == 16"),
    ("split_array_largest_sum", "Split non-empty non-negative integer list nums into k non-empty contiguous subarrays to minimize the largest subarray sum; return that minimized max sum.",
     "assert split_array_largest_sum([7,2,5,10,8], 2) == 18\nassert split_array_largest_sum([1,2,3,4,5], 2) == 9"),
    ("max_sliding_sum_at_least_k", "Given integer array nums (may contain negatives) and k >= 1, return shortest subarray length with sum >= k, or -1.",
     "assert max_sliding_sum_at_least_k([2,-1,2], 3) == 3\nassert max_sliding_sum_at_least_k([84,-37,32,40,95], 167) == 3\nassert max_sliding_sum_at_least_k([1,2], 4) == -1"),
    ("count_range_sum", "Given integer array nums and bounds lower <= upper, return number of range sums S(i,j) (i<=j) in [lower, upper].",
     "assert count_range_sum([-2,5,-1], -2, 2) == 3\nassert count_range_sum([0], 0, 0) == 1"),
    ("parse_lisp_expr", "Evaluate simplified Lisp expression supporting ints, `(add e1 e2)`, `(mult e1 e2)`, and `(let v1 e1 v2 e2 ... expr)` with lexical scoping.",
     "assert parse_lisp_expr('(let x 2 (mult x (let x 3 y 4 (add x y))))') == 14\nassert parse_lisp_expr('(let x 1 y 2 x (add x y) (add x y))') == 5"),
]

_HARD_CODE_EVAL = [
    ("edit_distance_ops", "Given strings a and b, return minimum number of insert/delete/replace operations to turn a into b (handles empty strings).",
     "assert edit_distance_ops('horse','ros') == 3\nassert edit_distance_ops('intention','execution') == 5\nassert edit_distance_ops('','') == 0"),
    ("max_rect_binary_matrix", "Given 2D matrix of '0'/'1' strings, return area of largest rectangle containing only '1's.",
     "assert max_rect_binary_matrix([['1','0','1','0','0'],['1','0','1','1','1'],['1','1','1','1','1'],['1','0','0','1','0']]) == 6\nassert max_rect_binary_matrix([]) == 0"),
    ("russian_doll_envelopes", "Given envelopes [(w,h),...], return max number that can strictly nest (both w and h strictly greater).",
     "assert russian_doll_envelopes([(5,4),(6,4),(6,7),(2,3)]) == 3\nassert russian_doll_envelopes([(1,1),(1,1),(1,1)]) == 1"),
    ("kth_smallest_mult_table", "Return k-th smallest element (1-indexed) in an m x n multiplication table (1<=i<=m, 1<=j<=n).",
     "assert kth_smallest_mult_table(3, 3, 5) == 3\nassert kth_smallest_mult_table(2, 3, 6) == 6"),
    ("dungeon_min_hp", "Given m x n dungeon grid (ints), knight starts top-left -> bottom-right moving right/down, HP must always stay >= 1. Return min initial HP.",
     "assert dungeon_min_hp([[-2,-3,3],[-5,-10,1],[10,30,-5]]) == 7\nassert dungeon_min_hp([[0]]) == 1"),
    ("frog_jump_can_cross", "Given sorted stone positions starting at 0, first jump=1, next jump is k-1, k, or k+1. Return True iff frog reaches last stone.",
     "assert frog_jump_can_cross([0,1,3,5,6,8,12,17]) is True\nassert frog_jump_can_cross([0,1,2,3,4,8,9,11]) is False"),
    ("word_search_all", "Given 2D char board and list of words, return sorted list of unique words formed by 4-connected non-repeating paths.",
     "assert word_search_all([['o','a','a','n'],['e','t','a','e'],['i','h','k','r'],['i','f','l','v']], ['oath','pea','eat','rain']) == ['eat','oath']"),
    ("min_refuel_stops", "Given target miles, start_fuel, and stations [(pos, fuel), ...], return min refueling stops to reach target or -1.",
     "assert min_refuel_stops(100, 10, [(10,60),(20,30),(30,30),(60,40)]) == 2\nassert min_refuel_stops(100, 1, [(10,100)]) == -1"),
]


def _make_hard_code(split: str) -> List[Task]:
    bank = _HARD_CODE_TRAIN if split == "train" else _HARD_CODE_EVAL
    tasks: List[Task] = []
    for i, (fn_name, desc, tests) in enumerate(bank):
        prompt = (
            f"Write a clean, optimal Python function `{fn_name}` solving: {desc}\n"
            f"Handle edge cases carefully. Return only a single ```python``` code block defining `{fn_name}` (with stdlib imports if needed)."
        )
        tasks.append(Task(
            id=f"hcode_{split}_{i:03d}_{fn_name}",
            split=split,
            category="hard_code",
            messages=[{"role": "user", "content": prompt}],
            minimal_should_think=True,
            meta={"fn_name": fn_name, "tests": tests},
        ))
    return tasks


# ---------------------------------------------------------------------------
# D. DEEP ARCHITECTURE / DEBUGGING / MULTI-CONSTRAINT SYNTHESIS (40 train / 10 eval)
#    (Open-ended high-complexity prompts explicitly anchored to Tier 2/3 so the router
#     recognizes real-world non-benchmark deep tasks like debugging & architecture!)
# ---------------------------------------------------------------------------
_DEEP_TRAIN = [
    ("Design a lock-free multi-producer single-consumer ring buffer in C++20 for audio DSP frames, detailing memory_order acquire/release/relaxed invariants, cache-line padding against false sharing, and ABA/wraparound proofs.", 3),
    ("We have a sporadic GPU page fault on AMD RDNA 3.5 under concurrent Vulkan/ROCm DMA transfers with unified memory. Walk through a systematic root-cause isolation plan across kernel page-table eviction, GTT pinning, fence synchronization, and driver bisecting.", 3),
    ("Architect a multi-tenant KV prefix cache eviction policy for an LLM inference server running hybrid recurrent (GDN) + sparse-attention (DSA) layers where recurrent states are 40 MB/slot and paged KV is 680 B/tok. Compare cost models, fragmentation, and thrashing prevention.", 3),
    ("Prove rigorously why a naive read-modify-write CAS loop on a 2-phase commit coordinator log can livelock under asymmetric network partitions, and redesign the state transitions to guarantee progress under partial synchrony.", 3),
    ("Debug this race condition: two async Python tasks share an aiohttp connection pool and a per-session SQLite WAL connection; under C=16 load, occasional 'database is locked' errors cascade into request timeouts. Analyze every interaction and provide a concrete fix.", 2),
    ("Compare Raft, Multi-Paxos, and Viewstamped Replication across leader lease safety under clock drift, log compaction bandwidth, and tail latency during single-AZ packet loss.", 3),
    ("Write a complete threat model and defense-in-depth architecture for an autonomous coding agent that executes untrusted tool outputs while holding SSH access to staging servers and read-only production metrics.", 3),
    ("Analyze why an INT4 weight-only GEMV kernel on RDNA 3.5 hits a performance cliff at batch size 16 vs 8 due to VGPR occupancy and LDS bank conflicts, and propose a tiling + register-pressure budget.", 3),
    ("Design a zero-downtime PostgreSQL migration splitting a 400M-row `events` table into monthly range partitions with foreign-key references, backfill throttling, dual-write triggers, and atomic cutover with instant rollback.", 3),
    ("Explain mathematically why low-rank adaptation on residual stream outputs (`y + B(A y)`) preserves base-model Jacobian conditioning better than unscaled full-weight fine-tuning on small (N=200) datasets, and derive optimal rank vs regularization tradeoffs.", 3),
    ("Our Linux WireGuard tunnel between two sites shows 940 Mbps via iperf3 TCP single-stream, but SMB file transfers stall at 12 MB/s with periodic 3-second pauses. Diagnose MTU/MSS clamping, GRO/GSO offload bugs, and socket buffer interactions.", 2),
    ("Design an end-to-end observability pipeline (traces, structured logs, Prometheus histograms) for a distributed streaming LLM proxy so you can correlate TTFT spikes with KV cache misses, queue depth, and downstream client aborts.", 2),
    ("Compare B-trees, LSM-trees, and Bw-trees for NVMe SSD write amplification under a 70% random-update / 30% range-scan workload with 1 KB values, including compaction I/O spikes.", 2),
    ("Audit this authentication design: JWT access tokens (15m TTL, RS256) + opaque refresh tokens in Redis with rotation. Analyze replay windows during concurrent mobile requests, clock skew, key rollover, and revocation race conditions.", 3),
    ("Design a deterministic replay harness for a distributed trading matching engine that supports microsecond-level event ordering, fault injection, and bit-identical state checksum verification across C++ compiler versions.", 3),
    ("Derive the exact memory bandwidth and arithmetic intensity roof-line for grouped-query attention vs multi-query attention at context lengths 4K, 64K, and 512K with FP8 KV cache.", 3),
    ("A Kubernetes StatefulSet running a 3-node etcd cluster lost quorum after a rolling kernel upgrade left two nodes with corrupted WAL segments. Write the exact disaster recovery runbook preserving committed transactions without split-brain.", 3),
    ("Compare WebRTC ICE/TURN/DTLS audio pipelines vs WebSocket Opus streaming for a bidirectional voice AI assistant: analyze jitter buffers, barge-in cancellation latency, NAT traversal failure modes, and packet-loss concealment.", 2),
    ("Design a safe canary + automated rollback controller for deploying quantized LLM checkpoints that detects subtle accuracy regressions (tool-call schema drift, thinking loops, refusal shifts) before 100% traffic cutover.", 2),
    ("Explain how speculative decoding rejection sampling guarantees exact target distribution equivalence, and analyze what happens to acceptance rate when a LoRA adapter shifts the target logits while the draft model stays frozen.", 3),
    ("Troubleshoot a Docker Compose stack where container DNS resolution intermittently adds 5-second delays on Alpine-based containers talking to host-networked services. Explain musl parallel A/AAAA lookups, conntrack races, and ndots:5.", 2),
    ("Design a hybrid BM25 + dense vector + cross-encoder retrieval architecture for a 500K-document internal engineering wiki with strict per-user ACL filtering that avoids post-filtering recall collapse.", 2),
    ("Analyze the numerical stability of online softmax and FlashAttention-2 under BF16 accumulation when attention logits have extreme outliers (magnitude > 40), and derive when FP32 rescaling is mandatory.", 3),
    ("Plan a migration from a monolithic Celery/Redis job queue to a durable workflow engine (Temporal) for long-running ML training and deployment pipelines with idempotent GPU lease cleanup.", 2),
    ("Compare eBPF XDP vs nftables vs HAProxy for rate-limiting abusive OpenAI-compatible API traffic by token-bucket per API key without adding > 0.5 ms p99 latency.", 2),
    ("Write a thorough postmortem template and root-cause analysis methodology for an incident where an unpinned dependency update caused silent memory leaks over 72 hours before triggering OOM kills.", 2),
    ("Explain how ZFS ARC, L2ARC, and SLOG interact under synchronous PostgreSQL WAL writes vs asynchronous bulk checkpoint writes, and calculate optimal `recordsize` and `ashift` settings.", 2),
    ("Design a compiler pass for fusing elementwise RMSNorm + FP8 quantization into a single GPU kernel, detailing warp-level reduction, dynamic absmax scaling, and register spilling mitigation.", 3),
    ("Analyze deadlock and starvation risks in a continuous-batching LLM scheduler that mixes long-prefill requests (128K tokens) with interactive short-decode requests across 16 KV slots, and design a chunked-prefill preemption policy.", 3),
    ("Debug why a Rust async Tokio service leaks file descriptors only under TLS client disconnects during HTTP/2 streaming responses, and design an integration test that reproduces it deterministically.", 2),
    ("Compare LoRA, DoRA, AdaLoRA, and VeRA for adapting Mixture-of-Experts models with quantized routed experts: analyze gradient variance, routing collapse, and inference fusion overhead.", 2),
    ("Design a zero-trust SSH certificate authority using short-lived Ed25519 certs, hardware YubiKey touch policies, audit logging, and break-glass offline recovery.", 2),
    ("Explain the subtleties of IEEE-754 BF16 vs FP16 vs MXFP4 (E2M1 + E8M0) dynamic range, subnormal handling, and round-to-nearest-even bias when accumulating 4096-element dot products.", 2),
    ("Architect a local-first personal knowledge sync system across Linux desktop, laptop, and mobile using CRDTs over WireGuard with end-to-end encryption and conflict-free attachment deduplication.", 3),
    ("Diagnose a production Linux server experiencing high `si`/`so` swap thrashing and `kswapd0` 100% CPU spikes despite 40 GB of seemingly free page cache on an NVMe-backed unified memory system.", 2),
    ("Design a strict JSON-schema constrained decoding grammar engine using pushdown automata that supports recursive schemas, `anyOf`/`oneOf`, and zero-overhead token mask caching across batched requests.", 3),
    ("Compare formal verification approaches (TLA+, Alloy, Kani/CBMC) for verifying a distributed lease manager with fencing tokens; explain which liveness vs safety bugs each tool catches best.", 3),
    ("Analyze how HTTP/2 head-of-line blocking, TCP BBR vs CUBIC, and reverse-proxy buffering interact when streaming Server-Sent Events (SSE) for real-time LLM token generation over lossy cellular links.", 2),
    ("Design an incremental backup and bit-rot verification system using Borg/Restic + ZFS snapshots + offsite S3 Object Lock with automated monthly restore drills.", 2),
    ("Formulate a mathematical cost-benefit model for dynamic thinking-effort routing that balances token latency, KV-cache invalidation penalty, and task failure probability across multi-turn conversations.", 3),
]

_DEEP_EVAL = [
    ("Design a wait-free single-producer single-consumer telemetry ring buffer in Rust using atomic fences, proving absence of data races and explaining cache-coherency traffic on multi-CCD AMD EPYC CPUs.", 3),
    ("A distributed cache cluster suffers a thundering-herd outage every time a hot key expires under 50K RPS. Compare probabilistic early expiration, request coalescing (singleflight), and stale-while-revalidate with exact failure modes.", 2),
    ("Prove why two-generals consensus is impossible over an asynchronous lossy channel, and explain how Raft's randomized election timeouts circumvent FLP in practice while preserving safety.", 3),
    ("Diagnose an intermittent kernel soft-lockup during heavy NVMe I/O + ROCm GPU compute on Fedora 44 (Linux 7.4), detailing `perf`, `ftrace`, IOMMU/ATS settings, and PCIe ASPM isolation steps.", 3),
    ("Architect a multi-region active-active feature flag service with sub-millisecond local reads, strong auditability, kill-switch propagation under 2 seconds, and graceful degradation during control-plane outages.", 2),
    ("Analyze the memory-access pattern and bank-conflict hazards of transposing a 32x32 FP32 tile in GPU shared memory (LDS) on RDNA 3.5 wave32, and derive the exact padding stride that eliminates conflicts.", 3),
    ("Design a database schema and idempotency architecture for a double-entry financial ledger handling concurrent transfers, partial refunds, currency conversions, and point-in-time balance audits.", 3),
    ("Debug why a Python FastAPI streaming proxy buffers SSE chunks for 10 seconds behind Nginx + Cloudflare despite `X-Accel-Buffering: no`, covering gzip compression, HTTP/1.1 chunked encoding, and proxy read buffers.", 2),
    ("Compare speculative decoding tree verification vs linear chain verification on memory-bandwidth-bound GPUs, deriving the break-even acceptance rate where tree verification outperforms chain verification.", 3),
    ("Design a secure sandboxed execution environment for running untrusted LLM-generated Python unit tests at 200 runs/sec with strict CPU, memory, syscall (seccomp), and network isolation.", 2),
]


def _make_deep_tasks(split: str) -> List[Task]:
    bank = _DEEP_TRAIN if split == "train" else _DEEP_EVAL
    return [
        Task(
            id=f"deep_{split}_{i:03d}",
            split=split,
            category="deep",
            messages=[{"role": "user", "content": prompt}],
            minimal_should_think=True,
            meta={"forced_tier": tier},
        )
        for i, (prompt, tier) in enumerate(bank)
    ]


def build_router_datasets() -> Tuple[List[Task], List[Task]]:
    base_tr, base_ev = build_base_datasets()
    train = list(base_tr) + _make_hard_math("train", 50, seed=7101) + _make_logic_puzzles("train", 40, seed=7201) + _make_hard_code("train") + _make_deep_tasks("train")
    ev = list(base_ev) + _make_hard_math("eval", 12, seed=8101) + _make_logic_puzzles("eval", 10, seed=8201) + _make_hard_code("eval") + _make_deep_tasks("eval")

    tr_p = {t.messages[-1]["content"].strip().lower() for t in train}
    ev_p = {t.messages[-1]["content"].strip().lower() for t in ev}
    overlap = tr_p & ev_p
    assert not overlap, f"Train/eval prompt overlap: {overlap}"
    return train, ev


def verify_router_response(task: Task, content: str, tool_calls: List[dict]) -> Tuple[bool, str]:
    if task.category in ("casual", "json", "tools", "math", "code"):
        return base_verify(task, content, tool_calls)
    c = (content or "").strip()
    if task.category == "hard_math":
        want = task.meta["answer"]
        m = re.findall(r"Answer:\s*(-?\d+)", c, re.IGNORECASE)
        if not m:
            nums = re.findall(r"-?\d+", c)
            if not nums:
                return False, "no_number"
            got = int(nums[-1])
        else:
            got = int(m[-1])
        return (got == want, "ok" if got == want else f"wrong({got}!={want})")
    if task.category == "logic":
        if "answer" in task.meta:
            want = task.meta["answer"]
            m = re.findall(r"Answer:\s*(-?\d+)", c, re.IGNORECASE)
            if not m:
                nums = re.findall(r"-?\d+", c)
                if not nums:
                    return False, "no_number"
                got = int(nums[-1])
            else:
                got = int(m[-1])
            return (got == want, "ok" if got == want else f"wrong({got}!={want})")
        want_s = task.meta["answer_str"]
        m = re.findall(r"Answer:\s*([A-Za-z]+)", c, re.IGNORECASE)
        got_s = m[-1].lower() if m else (c.split()[-1].strip(".,!*`\"'").lower() if c.split() else "")
        return (got_s == want_s, "ok" if got_s == want_s else f"wrong({got_s!r}!={want_s!r})")
    if task.category == "hard_code":
        m = re.search(r"```(?:python)?\s*\n(.*?)```", c, re.DOTALL | re.IGNORECASE)
        code = m.group(1) if m else c
        if f"def {task.meta['fn_name']}" not in code:
            return False, "missing_def"
        script = code + "\n\n" + task.meta["tests"] + "\nprint('PASS')\n"
        try:
            r = subprocess.run([sys.executable, "-I", "-c", script], capture_output=True, text=True, timeout=3.0)
        except subprocess.TimeoutExpired:
            return False, "timeout"
        if r.returncode != 0 or "PASS" not in r.stdout:
            err = (r.stderr or r.stdout).strip().splitlines()[-1:] or ["failed"]
            return False, f"test_fail({err[0][:60]})"
        return True, "ok"
    if task.category == "deep":
        # Open-ended high-complexity architecture/debugging: verified via length & forced_tier
        return (len(c) >= 200, "ok" if len(c) >= 200 else "too_short")
    return False, "unknown"


if __name__ == "__main__":
    from collections import Counter
    tr, ev = build_router_datasets()
    print(f"Router datasets: train={len(tr)} {dict(Counter(t.category for t in tr))}")
    print(f"                 eval ={len(ev)} {dict(Counter(t.category for t in ev))}")
