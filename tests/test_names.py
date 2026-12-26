"""The optional list of element names in the prompt."""
import re

import data_prep as dp


def node(role, **more):
    return {"role": role, "children": [], **more}


def test_without_names_the_prompt_is_the_one_used_in_training():
    assert dp.prompt_for({"task": "Open it"}) == dp.PROMPT.format(task="Open it")
    assert dp.prompt_for({"task": "Open it", "names": {}}) == dp.PROMPT.format(task="Open it")


def test_names_are_listed_by_letter_before_the_question():
    text = dp.prompt_for({"task": "Share {it}", "names": {"C": "button", "A": 'button "Share {x}"'}})
    assert 'A: button "Share {x}"\nC: button\nWhich element should be clicked' in text
    assert "Task: Share {it}\n" in text


def test_a_task_with_the_words_of_the_question_stays_whole():
    text = dp.prompt_for({"task": "Which element should be clicked", "names": {"A": "button"}})
    assert "Task: Which element should be clicked\n" in text
    assert text.index("A: button") > text.index("Task:")


def test_describe():
    assert dp.describe(node("AXButton", name="Add_files")) == 'button "Add files"'
    assert dp.describe(node("AXPopUpButton", value="Excel")) == 'pop up button "Excel"'
    assert dp.describe(node("AXButton", name="empty-name_12")) == "button"
    assert dp.describe(node("AXButton", role_description="close button")) == "close button"
    assert dp.describe(node("AXCheckBox", value="1")) == "check box"         # a state, not a name
    assert dp.describe(node("AXLink", children=[node("AXStaticText", value="News")])) == 'link "News"'
    assert len(dp.describe(node("AXButton", name="x" * 200))) < 70


def test_a_name_cannot_hold_a_control_token():
    for token in ("<|endoftext|>", "<think>", "</think>", "<tool_call>", "<<think>", "<|im_end|>"):
        said = dp.describe(node("AXButton", name=f"Save {token} now"))
        assert not re.search(r"<[|/A-Za-z]", said) and said.startswith('button "Save <')
    assert dp.describe(node("AXButton", name="A > B < 3")) == 'button "A > B < 3"'


def test_the_risk_check_reads_the_name_that_the_model_sees():
    import assist
    row = node("AXRow", value="1", children=[node("AXStaticText", value="Delete")])
    assert dp.describe(row) == 'row "Delete"' and assist.is_risky("click it", row)


def test_the_value_of_a_password_field_is_never_described():
    assert dp.describe(node("AXTextField", secure=True, value=None)) == "text field"
    assert dp.describe(node("AXSecureTextField", value="hunter2")) == "secure text field"


def test_choose_gives_the_model_the_name_of_each_letter():
    import assist
    from PIL import Image
    items = [{"box": (100 + 200 * i, 200, 160 + 200 * i, 240), "node": node("AXButton", name=n)}
             for i, n in enumerate(("Save", "Share", ""))]
    seen = []

    def score(_, letters, names):
        seen.append(names)
        assert sorted(names) == letters
        share = next(l for l in letters if names[l] == 'button "Share"')
        return {**dict.fromkeys(letters, 0.01), "0": 0.01, share: 0.9}
    choice, _, _ = assist.choose(Image.new("RGB", (1000, 700), "white"), (0, 0, 1000, 700), items, [], score, names=True)
    assert choice is items[1]
    assert sorted(seen[0].values()) == ["button", 'button "Save"', 'button "Share"']
