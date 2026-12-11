from badminton_analyzer.tracking.report import END, START, per_match, render, write_results


def summary(tracker, split, rallies):  # rallies: (match, tp, fp1, fp2, fn, tn)
    per_rally = [{"match": m, "rally": f"r{i}", "frames": tp + fp1 + fp2 + fn + tn, "seconds": 1.0,
                  "counts": {"tp": tp, "fp1": fp1, "fp2": fp2, "fn": fn, "tn": tn}}
                 for i, (m, tp, fp1, fp2, fn, tn) in enumerate(rallies)]
    tot = {k: sum(r["counts"][k] for r in per_rally) for k in ("tp", "fp1", "fp2", "fn", "tn")}
    return {"tracker": tracker, "split": split, "counts": tot, "precision": 0.5, "recall": 0.5, "f1": 0.5,
            "accuracy": 0.5, "frames": sum(r["frames"] for r in per_rally), "fps": 10.0,
            "per_rally": per_rally, "provenance": {"scored": "2026-12-11", "weights_sha256": {"weights": "abcdef123456"}}}


def test_per_match_sums_rallies_of_each_match():
    s = summary("yolo", "test", [("Test/match1", 8, 0, 0, 2, 0), ("Test/match1", 2, 0, 0, 0, 0),
                                 ("Test/match3", 1, 9, 0, 0, 0)])
    rows = per_match(s)
    assert rows["Test/match1"]["f1"] == 2 * 1.0 * (10 / 12) / (1.0 + 10 / 12)  # P 1.0, R 10/12
    assert rows["Test/match3"]["counts"]["fp1"] == 9 and rows["Test/match3"]["precision"] == 0.1


def test_render_shows_per_match_f1_and_provenance():
    text = render([summary("yolo", "test", [("Test/match1", 8, 2, 0, 0, 0), ("Test/match3", 1, 9, 0, 0, 0)])],
                  ["test"])
    assert "| Test/match3 |" in text and "0.182" in text  # match3's F1 for yolo: P 0.1, R 1.0
    assert "abcdef12" in text and "2026-12-11" in text


def test_write_results_keeps_hand_written_notes(tmp_path):
    out = tmp_path / "tracking.md"
    write_results(out, "table v1")
    out.write_text(out.read_text(encoding="utf-8") + "my analysis\n", encoding="utf-8")
    write_results(out, "table v2")
    text = out.read_text(encoding="utf-8")
    assert "table v2" in text and "table v1" not in text and "my analysis" in text
    assert text.index(START) < text.index("table v2") < text.index(END)
