from collections import Counter
from itertools import combinations

import pytest
from distill_envs.tau2 import Trouble, code, practice, refuse_exam, tasks_for, trouble

FAULTS = ["airplane_mode_on", "data_mode_off", "unseat_sim_card", "bad_vpn", "data_saver_mode_on", "contract_end"]


def task(kind, faults, persona="Hard"):
    return f"[{kind}]{'|'.join(faults)}[PERSONA:{persona}]"


ALL = [task(k, c) for k in ("mms_issue", "service_issue") for n in (1, 2, 3, 4) for c in combinations(FAULTS, n)]
TRAIN = [task("mms_issue", c) for c in list(combinations(FAULTS, 2))[:6]]
TRAIN += [task("service_issue", c) for c in list(combinations(FAULTS, 3))[:3]]
EXAM = [task("mms_issue", c) for c in list(combinations(FAULTS, 2))[6:9]]


def test_a_fingerprint_is_of_the_trouble_and_not_of_the_customer():
    a, b = task("mms_issue", ["bad_vpn", "contract_end"]), task("mms_issue", ["contract_end", "bad_vpn"], "None")
    assert code(a) == code(b) != code(task("service_issue", ["bad_vpn", "contract_end"]))


def test_a_task_is_the_same_trouble_for_another_customer_and_in_another_order():
    a, b = task("mms_issue", ["bad_vpn", "contract_end"]), task("mms_issue", ["contract_end", "bad_vpn"], "None")
    assert trouble(a) == trouble(b) == Trouble("mms_issue", frozenset({"bad_vpn", "contract_end"}))
    assert trouble(a) != trouble(task("service_issue", ["bad_vpn", "contract_end"]))
    assert trouble("[mobile_data_issue]bad_vpn").faults == {"bad_vpn"}


@pytest.mark.parametrize("name", ["", "7", "airplane_mode_on", "[mms_issue]", "[mms_issue][PERSONA:Hard]"])
def test_another_domains_task_is_refused(name):
    with pytest.raises(ValueError, match="not the name"):
        trouble(name)


def test_practice_is_like_training_and_shares_no_trouble_with_it_or_the_exam():
    drawn = practice(ALL, TRAIN, EXAM, 6)
    assert Counter(trouble(t).kind for t in drawn) == {"mms_issue": 4, "service_issue": 2}
    assert [len(trouble(t).faults) for t in drawn] == [2, 2, 2, 2, 3, 3]
    assert len({trouble(t) for t in drawn}) == 6
    assert not {trouble(t) for t in drawn} & {trouble(t) for t in (*TRAIN, *EXAM)}


def test_practice_doesnt_depend_on_the_order_of_the_list():
    assert practice(ALL, TRAIN, EXAM, 6) == practice(ALL[::-1], TRAIN, EXAM, 6)


def test_when_no_task_has_as_many_faults_the_nearest_is_taken():
    few = [t for t in ALL if len(trouble(t).faults) != 3]
    drawn = [trouble(t) for t in practice(few, TRAIN, EXAM, 6)]
    assert {len(t.faults) for t in drawn if t.kind == "service_issue"} <= {2, 4}


def test_when_nothing_is_left_it_says_so():
    with pytest.raises(ValueError, match="no mms_issue is left"):
        practice(TRAIN, TRAIN, EXAM, 3)
    with pytest.raises(ValueError, match="between 1 and 9"):
        practice(ALL, TRAIN, EXAM, 10)


def test_each_part_has_its_tasks_and_an_exam_task_in_training_stops_everything():
    ten = [*TRAIN, *(task("service_issue", c) for c in list(combinations(FAULTS, 4))[:12])]
    splits = {"train": ten, "test": EXAM}
    assert tasks_for("train", splits, ALL) == ten and tasks_for("exam", splits, ALL) == EXAM
    with pytest.raises(ValueError, match="no such part"):
        tasks_for("test", splits, ALL)
    # the same faults with another customer
    spoilt = {"train": [*ten, EXAM[0].replace("Hard", "Easy")], "test": EXAM}
    with pytest.raises(ValueError, match="1 of these tasks are in the exam"):
        tasks_for("train", spoilt, ALL)
    with pytest.raises(ValueError, match="nothing could be caught"):
        refuse_exam(ten, [])
