import pytest

mx = pytest.importorskip("mlx.core")
import merge_colab as mc

NAME = "model.language_model.layers.0.mlp.up_proj"


def adapter(a, b, name=NAME):
    return {f"base_model.model.{name}.lora_A.weight": a, f"base_model.model.{name}.lora_B.weight": b}


def test_merge_adds_scaled_product_and_keeps_the_rest():
    a, b = mx.array([[1.0, 2.0, 3.0]]), mx.array([[1.0], [10.0]])
    base = {NAME + ".weight": mx.ones((2, 3), dtype=mx.bfloat16), "other.weight": mx.zeros((2,))}
    out = mc.merge(base, mc.pairs(adapter(a, b)), mc.scale_of({"r": 1, "lora_alpha": 2}))
    assert out[NAME + ".weight"].tolist() == [[3, 5, 7], [21, 41, 61]]
    assert out[NAME + ".weight"].dtype == mx.bfloat16 and out["other.weight"].tolist() == [0, 0]


def test_bad_adapters_are_refused():
    a, b = mx.ones((1, 3)), mx.ones((2, 1))
    with pytest.raises(ValueError, match="not in the base"):
        mc.merge({}, mc.pairs(adapter(a, b)), 1)
    with pytest.raises(ValueError, match="incomplete"):
        mc.pairs({k: v for k, v in adapter(a, b).items() if "lora_A" in k})
    with pytest.raises(ValueError, match="unexpected"):
        mc.pairs({"strange.weight": a})
    with pytest.raises(ValueError, match="use_dora"):
        mc.scale_of({"r": 1, "lora_alpha": 1, "use_dora": True})
