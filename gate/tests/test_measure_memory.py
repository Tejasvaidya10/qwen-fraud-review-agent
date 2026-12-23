import ctypes

from measure_memory import _Usage, family, watch

TABLE = "  1 0\n 10 1\n 11 10\n 12 11\n 20 1\n"


def test_children_of_children_are_included():
    assert sorted(family(10, TABLE)) == [10, 11, 12]


def test_peak_is_the_largest_total_and_ends_with_the_server():
    totals = iter([100, 700, 300])
    now = {}

    def step(_=None):
        total = next(totals, None)
        now.update({10: None if total is None else total - 50, 11: 30, 12: 20})

    step()
    assert watch(10, 1, read=now.get, list_processes=lambda: TABLE, sleep=step) == (700, 3)


def test_ctrl_c_keeps_the_peak():
    def stop(_):
        raise KeyboardInterrupt

    assert watch(10, 1, read={10: 5}.get, list_processes=lambda: "10 1\n", sleep=stop) == (5, 1)


def test_a_missing_process_gives_no_samples():
    assert watch(10, 1, read=lambda pid: None) == (0, 0)


def test_the_structure_matches_the_system_header():
    assert ctypes.sizeof(_Usage) == 96 and _Usage.phys_footprint.offset == 72
