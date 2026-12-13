"""Cross-check the campaign summaries against the split-by-bin rows."""
from collections import Counter
from pathlib import Path

Docs = Path(__file__).resolve().parents[2] / "docs"
Campaigns = {
    "stage-a": (1200, 977, 200, 160),
    "broad": (3600, 2871, 720, 577),
}

for Name, Expected in Campaigns.items():
    Report = Docs / f"{Name}-validation-report.md"
    Groups, Totals, Test = {}, {}, Counter()
    for Line in Report.read_text(encoding="utf-8").splitlines():
        Cells = Line.strip("|").split("|")
        if len(Cells) != 13 or Cells[1] not in {"全部", "train", "validation", "test"}:
            continue
        Group, Split, Bin = Cells[:3]
        Row = Counter({i: int(Cells[i]) for i in [3, 4, *range(6, 13)]})
        if Row[3] != Row[4] + sum(Row[i] for i in range(6, 10)):
            raise ValueError(f"Outcome counts disagree in {Line}")
        if Split == "全部":
            Totals[Group] = Row
        else:
            Groups.setdefault(Group, Counter()).update(Row)
            if Split == "test" and Group != "双侧近邻":
                Test.update(Row)
    if Groups != Totals:
        raise ValueError(f"{Name}: split-by-bin counts disagree with group totals")
    AllRows = sum(Totals.values(), Counter())
    Actual = AllRows[3], AllRows[4], Test[3], Test[4]
    if Actual != Expected:
        raise ValueError(f"{Name}: expected {Expected}, found {Actual}")
    print(f"{Name}: accepted {AllRows[4]}/{AllRows[3]}, "
          f"independent test {Test[4]}/{Test[3]}")
