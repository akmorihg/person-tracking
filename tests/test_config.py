from pt import config as cfgmod


def test_extends_chain(tmp_path):
    base = tmp_path / "base.yaml"
    base.write_text("a: 1\nb:\n  c: 2\n  d: 3\n")
    child = tmp_path / "child.yaml"
    child.write_text(f"extends: {base}\nb:\n  c: 20\ne: 5\n")
    cfg = cfgmod.load(child)
    assert cfg["a"] == 1 and cfg["b"]["c"] == 20 and cfg["b"]["d"] == 3 and cfg["e"] == 5
    assert cfgmod.method_name(cfg) == "child"


def test_repo_configs_load():
    import pathlib
    methods = sorted(pathlib.Path("configs/methods").glob("*.yaml"))
    names = {p.stem for p in methods}
    # assert the set, not a count: adding a baseline is not a regression
    assert {"b1_bytetrack", "b2_ocsort", "v1_fixed_lambda", "v2_adaptive_always", "v3_full",
            "v4_conf_reliability"} <= names
    for m in methods:
        cfg = cfgmod.load(m)
        assert cfg["tracker"]["name"] in {"ocsort", "raocsort", "bytetrack", "deepocsort",
                                          "hybridsort", "boosttrack"}
        assert cfg["detector"]["id_mot17"] == "yolo_x_mot20"       # A1 protocol
        assert cfg["detector"]["id_mot20"] == "yolo_x_mot17"
