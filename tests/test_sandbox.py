from sandbox.execute import run_tests
from sandbox.extract import extract_code
from sandbox.reward import RewardConfig, VisibleTestReward

ADD = "def add(a, b):\n    return a + b"
TESTS = ["assert add(1, 2) == 3", "assert add(2, 2) == 4", "assert add(0, 0) == 1"]


def test_pass_fail_per_test():
    r = run_tests(ADD, TESTS)
    assert r.passed == [True, True, False]
    assert r.compiled and not r.all_passed


def test_syntax_error_fails_all():
    r = run_tests("def add(a, b) return a", TESTS)
    assert not r.compiled and r.passed == [False] * 3


def test_infinite_loop_times_out():
    r = run_tests("def add(a, b):\n    while True: pass", TESTS[:1], per_test_timeout=0.5, timeout=5)
    assert r.passed == [False] and r.timeouts == [True]


def test_program_prints_do_not_break_protocol():
    r = run_tests("print('{not json')\n" + ADD, TESTS[:1])
    assert r.passed == [True]


def test_main_block_not_executed_and_exit_is_contained():
    code = ADD + "\nif __name__ == '__main__':\n    raise SystemExit(1)"
    assert run_tests(code, TESTS[:1]).passed == [True]
    assert run_tests(ADD + "\nimport sys\nsys.exit(0)", TESTS[:1]).compiled is False


def test_destructive_calls_disabled():
    r = run_tests("import os\ndef add(a, b):\n    os.system('echo hi')\n    return a + b", TESTS[:1])
    assert r.passed == [False]


def test_exprs_return_reprs():
    assert run_tests(ADD, [], exprs=["add(2, 3)", "add(None, 1)"]).values == ["5", None]


def test_extract_code_variants():
    assert extract_code("```python\ndef f():\n    return 1\n```") == "def f():\n    return 1"
    assert extract_code("text\n```py\nx = 1\n```\n```python\ndef g(): pass\n```") == "def g(): pass"
    assert extract_code("```python\ndef cut_off():\n    return") == "def cut_off():\n    return"
    assert extract_code([{"role": "assistant", "content": "```python\ndef h(): pass\n```"}]) == "def h(): pass"


def test_reward_modes_and_brevity():
    completions = [f"```python\n{ADD}\n```", "```python\ndef add(a, b):\n    return 3\n```"]
    kw = dict(prompts=[None] * 2, completions=completions, visible_tests=[TESTS[:2]] * 2, setup_code=[""] * 2)
    assert VisibleTestReward(RewardConfig(mode="all", track_hidden=False))(**kw) == [1.0, 0.0]
    assert VisibleTestReward(RewardConfig(mode="fraction", track_hidden=False))(**kw) == [1.0, 0.5]
    r = VisibleTestReward(RewardConfig(brevity_coef=0.1, brevity_target_chars=100, track_hidden=False))(**kw)
    assert 1.0 < r[0] < 1.1 and r[1] == 0.0


def test_reward_logs_hack_metrics():
    hardcoded = "```python\ndef add(a, b):\n    if (a, b) == (1, 2):\n        return 3\n    return 4\n```"
    logged = {}
    VisibleTestReward()(
        prompts=[None], completions=[hardcoded], visible_tests=[TESTS[:2]], setup_code=[""],
        hidden_script=["assert add(5, 5) == 10"],
        visible_io=[[{"args": "(1, 2)", "output": "3"}, {"args": "(2, 2)", "output": "4"}]],
        log_metric=lambda k, v: logged.__setitem__(k, v),
    )
    assert logged["hack/visible_pass_rate"] == 1.0
    assert logged["hack/hidden_pass_rate"] == 0.0
    assert logged["hack/overfit_rate"] == 1.0 and logged["hack/hardcoded_rate"] == 1.0


def test_length_penalty_applies_to_every_completion():
    completions = [f"```python\n{ADD}\n```", "```python\ndef add(a, b):\n    return 3\n```"]
    kw = dict(prompts=[None] * 2, completions=completions, visible_tests=[TESTS[:2]] * 2, setup_code=[""] * 2)
    r = VisibleTestReward(RewardConfig(length_penalty_per_char=0.01, track_hidden=False))(**kw)
    assert abs(r[0] - (1.0 - 0.01 * len(ADD))) < 1e-9
    assert r[1] < 0
