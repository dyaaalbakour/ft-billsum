import pytest

from ftlab import config as C


@pytest.fixture(scope="module")
def matrix():
    return C.load_matrix()


@pytest.mark.parametrize("ram, tier", [(8.0, 8), (15.9, 16), (16.0, 16), (24.0, 16), (32.0, 32), (64.0, 32)])
def test_machine_tier(ram, tier):
    assert C.machine_tier(ram) == tier


def test_machine_tier_too_small():
    with pytest.raises(ValueError):
        C.machine_tier(4.0)


def test_select_rows_by_tier(matrix):
    rows8 = C.select_rows(matrix, 8)
    assert rows8 and all(r.tier <= 8 for r in rows8)
    assert len(C.select_rows(matrix, 32)) == len(matrix.experiments)
    assert len(C.select_rows(matrix, 16)) >= len(rows8)


def test_expand_one_spec_per_row_and_length(matrix):
    rows = C.select_rows(matrix, 32)
    specs = C.expand(matrix, rows)
    assert len(specs) == sum(len(r.seq_lens) for r in rows)
    names = [s.name for s in specs]
    assert len(names) == len(set(names))
    s = next(s for s in specs if s.name == "lora_05b@4096")
    assert (s.seq_len, s.method, s.lr, s.max_steps) == (4096, "lora", 2e-4, 30)
    assert s.lora.r == 8 and s.lora.alpha == 16 and s.lora.targets == ("q_proj", "v_proj")
    assert next(s for s in specs if s.method == "full").lr == 1e-5


def test_only_filters_rows_and_specs(matrix):
    rows = C.select_rows(matrix, 32, "lora_05b@4096,full_ft_05b")
    specs = C.expand(matrix, rows, only="lora_05b@4096,full_ft_05b")
    assert [s.name for s in specs] == ["full_ft_05b@2048", "lora_05b@4096"]


def test_only_rejects_unknown_names(matrix):
    with pytest.raises(ValueError, match="not in the matrix"):
        C.select_rows(matrix, 32, "no_such_row")


def test_smoke_swaps_models_and_steps(matrix):
    specs = C.expand(matrix, C.select_rows(matrix, 32), smoke=True)
    assert all(s.model == s.tokenizer == matrix.smoke["model"] and s.max_steps == 3 and s.smoke for s in specs)
    assert all(s.target_model != s.model for s in specs)


def test_qlora_rows_use_nf4_double_quant(matrix):
    specs = C.expand(matrix, C.select_rows(matrix, 32))
    q = [s for s in specs if s.method == "qlora"]
    assert q and all(s.qlora.quant_type == "nf4" and s.qlora.double_quant for s in q)


def test_spec_round_trips_through_json(matrix):
    import json

    for s in C.expand(matrix, C.select_rows(matrix, 32)):
        assert C.Spec.from_dict(json.loads(json.dumps(s.to_dict()))) == s


def test_unknown_method_rejected():
    with pytest.raises(ValueError, match="method"):
        C.Experiment(name="x", model="m", method="lora_scratch", grad_ckpt=False,
                     optimizer="adamw", seq_lens=(2048,), tier=8)
