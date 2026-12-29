import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from fraudscope import model as clf
from fraudscope.config import HF_MODEL_ID, LOCAL_MODEL_ID
from fraudscope.ui import score_tab
from fraudscope.ui.model_runtime import (
    _cached_model_runtime,
    get_model_runtime,
    model_configuration_key,
    runtime_cache_key,
)


class FakeTokenizer:
    def __init__(self, model_id):
        self.model_id = model_id


class FakeModel:
    def __init__(self, model_id):
        self.model_id = model_id
        self.eval_calls = 0

    def eval(self):
        self.eval_calls += 1
        return self


def test_hosted_model_loading(monkeypatch):
    calls = []

    tokenizer_mod = SimpleNamespace(
        from_pretrained=lambda model_id, **kwargs: (
            calls.append(("tokenizer", model_id, kwargs)) or FakeTokenizer(model_id)
        )
    )
    model_mod = SimpleNamespace(
        from_pretrained=lambda model_id, **kwargs: (
            calls.append(("model", model_id, kwargs)) or FakeModel(model_id)
        )
    )
    transformers = SimpleNamespace(
        AutoTokenizer=tokenizer_mod,
        AutoModelForSequenceClassification=model_mod,
    )
    monkeypatch.setitem(sys.modules, "transformers", transformers)

    tokenizer, model = clf.load_model(HF_MODEL_ID)
    assert tokenizer.model_id == HF_MODEL_ID
    assert model.model_id == HF_MODEL_ID
    assert model.eval_calls == 1
    assert (
        "tokenizer",
        HF_MODEL_ID,
        {"revision": "1614ca4cae7b5d1ccda94fba96237b4bed1f4ed7"},
    ) in calls


def test_local_fallback_after_hosted_loading_failure(monkeypatch):
    calls = []

    def load_tokenizer(model_id, **kwargs):
        calls.append(("tokenizer", model_id, kwargs))
        if model_id == HF_MODEL_ID:
            raise RuntimeError("hosted model unavailable")
        return FakeTokenizer(model_id)

    def load_model(model_id, **kwargs):
        calls.append(("model", model_id, kwargs))
        if model_id == HF_MODEL_ID:
            raise RuntimeError("hosted model unavailable")
        return FakeModel(model_id)

    transformers = SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=load_tokenizer),
        AutoModelForSequenceClassification=SimpleNamespace(from_pretrained=load_model),
    )
    monkeypatch.setitem(sys.modules, "transformers", transformers)

    tokenizer, model = clf.load_model(HF_MODEL_ID)
    assert tokenizer.model_id == LOCAL_MODEL_ID
    assert model.model_id == LOCAL_MODEL_ID
    assert ("tokenizer", LOCAL_MODEL_ID, {"local_files_only": True}) in calls
    assert ("model", LOCAL_MODEL_ID, {"local_files_only": True}) in calls


def test_offline_local_model_loading(monkeypatch):
    calls = []

    def load_tokenizer(model_id, **kwargs):
        calls.append(("tokenizer", model_id, kwargs))
        return FakeTokenizer(model_id)

    def load_model(model_id, **kwargs):
        calls.append(("model", model_id, kwargs))
        return FakeModel(model_id)

    transformers = SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=load_tokenizer),
        AutoModelForSequenceClassification=SimpleNamespace(from_pretrained=load_model),
    )
    monkeypatch.setitem(sys.modules, "transformers", transformers)

    tokenizer, model = clf.load_model(LOCAL_MODEL_ID)
    assert tokenizer.model_id == LOCAL_MODEL_ID
    assert model.model_id == LOCAL_MODEL_ID
    assert not any(kwargs.get("local_files_only") is False for _, _, kwargs in calls)


def test_local_calibration_loading(tmp_path):
    calibration = tmp_path / "calibration.json"
    calibration.write_text(
        json.dumps({"temperature": 1.6255133685583374, "max_length": 256}),
        encoding="utf-8",
    )
    temperature, max_length = clf.load_calibration(str(tmp_path))
    assert temperature == pytest.approx(1.6255133685583374)
    assert max_length == 256


def test_hosted_calibration_loading(monkeypatch, tmp_path):
    calibration = tmp_path / "calibration.json"
    calibration.write_text(
        json.dumps({"temperature": 1.6255133685583374, "max_length": 256}),
        encoding="utf-8",
    )

    huggingface_hub = pytest.importorskip("huggingface_hub")
    monkeypatch.setattr(
        huggingface_hub,
        "hf_hub_download",
        lambda repo_id, filename, revision: str(calibration),
    )
    temperature, max_length = clf.load_calibration(HF_MODEL_ID)
    assert temperature == pytest.approx(1.6255133685583374)
    assert max_length == 256


def test_shared_runtime_reuses_same_instance(monkeypatch):
    _cached_model_runtime.clear()
    calls = []

    monkeypatch.setattr(
        clf,
        "load_model_bundle",
        lambda model_id, revision: (
            calls.append(("bundle", model_id, revision))
            or clf.ModelBundle(
                model_id=model_id,
                resolved_model_id=model_id,
                model_source="hosted",
                calibration_source="hosted",
                revision=revision,
                tokenizer=object(),
                model=object(),
                temperature=1.6255133685583374,
                max_length=256,
            )
        ),
    )

    def make_predict_fn(tokenizer, model, batch_size, temperature, max_length):
        return lambda texts: np.array([
            [1.0 - (0.9 if "fake" in text else 0.2),
             0.9 if "fake" in text else 0.2]
            for text in texts
        ])

    monkeypatch.setattr(clf, "make_predict_fn", make_predict_fn)

    first = get_model_runtime("mock/model")
    second = get_model_runtime("mock/model")
    assert first is second
    assert calls == [
        (
            "bundle",
            "mock/model",
            "1614ca4cae7b5d1ccda94fba96237b4bed1f4ed7",
        )
    ]


def test_same_calibrated_prediction_across_runtime_consumers(monkeypatch):
    _cached_model_runtime.clear()
    monkeypatch.setattr(
        clf,
        "load_model_bundle",
        lambda model_id, revision: clf.ModelBundle(
            model_id=model_id,
            resolved_model_id=model_id,
            model_source="hosted",
            calibration_source="hosted",
            revision=revision,
            tokenizer=object(),
            model=object(),
            temperature=1.6255133685583374,
            max_length=256,
        ),
    )
    monkeypatch.setattr(
        clf,
        "make_predict_fn",
        lambda tokenizer, model, batch_size, temperature, max_length: (
            lambda texts: np.array([[0.1, 0.9] for _ in texts])
        ),
    )

    runtime = get_model_runtime("mock/model")
    direct = runtime.predict(["one"])
    batch = runtime.score_fake_probabilities(["one", "two"])
    assert direct[:, 1].tolist() == [0.9]
    assert batch.tolist() == [0.9, 0.9]


def test_cache_invalidation_when_model_id_changes(monkeypatch):
    _cached_model_runtime.clear()
    calls = []

    monkeypatch.setattr(
        clf,
        "load_model_bundle",
        lambda model_id, revision: (
            calls.append(model_id)
            or clf.ModelBundle(
                model_id=model_id,
                resolved_model_id=model_id,
                model_source="hosted",
                calibration_source="hosted",
                revision=revision,
                tokenizer=object(),
                model=object(),
                temperature=1.0,
                max_length=256,
            )
        ),
    )
    monkeypatch.setattr(
        clf,
        "make_predict_fn",
        lambda tokenizer, model, batch_size, temperature, max_length: (
            lambda texts: np.array([[0.5, 0.5] for _ in texts])
        ),
    )

    get_model_runtime("mock/model-a")
    get_model_runtime("mock/model-b")
    get_model_runtime("mock/model-a")
    assert calls == ["mock/model-a", "mock/model-b"]


def test_local_configuration_key_changes_with_calibration(tmp_path):
    tmp_path.joinpath("calibration.json").write_text(
        json.dumps({"temperature": 1.0, "max_length": 256}),
        encoding="utf-8",
    )
    first = model_configuration_key(str(tmp_path))
    tmp_path.joinpath("calibration.json").write_text(
        json.dumps({"temperature": 1.6255133685583374, "max_length": 256}),
        encoding="utf-8",
    )
    second = model_configuration_key(str(tmp_path))
    assert first != second


def test_hosted_weights_and_hosted_calibration_create_one_bundle(monkeypatch):
    transformers = SimpleNamespace(
        AutoTokenizer=SimpleNamespace(
            from_pretrained=lambda model_id, **kwargs: FakeTokenizer(model_id)
        ),
        AutoModelForSequenceClassification=SimpleNamespace(
            from_pretrained=lambda model_id, **kwargs: FakeModel(model_id)
        ),
    )
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setattr(
        clf,
        "_load_hosted_calibration",
        lambda model_id, revision: (1.6255133685583374, 256),
    )

    bundle = clf.load_model_bundle(HF_MODEL_ID, "release-v2")
    assert bundle.model_source == "hosted"
    assert bundle.calibration_source == "hosted"
    assert bundle.resolved_model_id == HF_MODEL_ID
    assert bundle.temperature == pytest.approx(1.6255133685583374)
    assert bundle.max_length == 256


def test_hosted_calibration_failure_creates_complete_local_fallback(monkeypatch):
    def load_tokenizer(model_id, **kwargs):
        if model_id == HF_MODEL_ID:
            return FakeTokenizer(model_id)
        return FakeTokenizer(model_id)

    def load_model(model_id, **kwargs):
        if model_id == HF_MODEL_ID:
            return FakeModel(model_id)
        return FakeModel(model_id)

    transformers = SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=load_tokenizer),
        AutoModelForSequenceClassification=SimpleNamespace(from_pretrained=load_model),
    )
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setattr(
        clf,
        "_load_hosted_calibration",
        lambda model_id, revision: (_ for _ in ()).throw(
            RuntimeError("calibration unavailable")
        ),
    )
    monkeypatch.setattr(
        clf,
        "load_calibration",
        lambda model_id, revision, **kwargs: (1.6255133685583374, 256),
    )

    bundle = clf.load_model_bundle(HF_MODEL_ID, "release-v2")
    assert bundle.model_source == "local_fallback"
    assert bundle.calibration_source == "local"
    assert bundle.resolved_model_id == LOCAL_MODEL_ID


def test_hosted_weight_failure_creates_complete_local_fallback(monkeypatch):
    def load_tokenizer(model_id, **kwargs):
        if model_id == HF_MODEL_ID:
            raise RuntimeError("hosted weights unavailable")
        return FakeTokenizer(model_id)

    def load_model(model_id, **kwargs):
        if model_id == HF_MODEL_ID:
            raise RuntimeError("hosted weights unavailable")
        return FakeModel(model_id)

    transformers = SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=load_tokenizer),
        AutoModelForSequenceClassification=SimpleNamespace(from_pretrained=load_model),
    )
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setattr(
        clf,
        "load_calibration",
        lambda model_id, revision, **kwargs: (1.6255133685583374, 256),
    )

    bundle = clf.load_model_bundle(HF_MODEL_ID, "release-v2")
    assert bundle.model_source == "local_fallback"
    assert bundle.calibration_source == "local"
    assert bundle.resolved_model_id == LOCAL_MODEL_ID


def test_invalid_custom_remote_model_fails_clearly(monkeypatch):
    transformers = SimpleNamespace(
        AutoTokenizer=SimpleNamespace(
            from_pretrained=lambda model_id, **kwargs: (_ for _ in ()).throw(
                RuntimeError("not found")
            )
        ),
        AutoModelForSequenceClassification=SimpleNamespace(
            from_pretrained=lambda model_id, **kwargs: (_ for _ in ()).throw(
                RuntimeError("not found")
            )
        ),
    )
    monkeypatch.setitem(sys.modules, "transformers", transformers)

    with pytest.raises(RuntimeError, match="could not load remote model"):
        clf.load_model_bundle("invalid/model", "main")


def test_local_model_path_override_loads_locally(tmp_path, monkeypatch):
    (tmp_path / "calibration.json").write_text(
        json.dumps({"temperature": 1.6255133685583374, "max_length": 256}),
        encoding="utf-8",
    )
    transformers = SimpleNamespace(
        AutoTokenizer=SimpleNamespace(
            from_pretrained=lambda model_id, **kwargs: FakeTokenizer(model_id)
        ),
        AutoModelForSequenceClassification=SimpleNamespace(
            from_pretrained=lambda model_id, **kwargs: FakeModel(model_id)
        ),
    )
    monkeypatch.setitem(sys.modules, "transformers", transformers)

    bundle = clf.load_model_bundle(str(tmp_path), "ignored")
    assert bundle.model_source == "local"
    assert bundle.resolved_model_id == str(tmp_path)
    assert bundle.calibration_source == "local"


def test_hosted_revision_changes_runtime_cache_key():
    first = runtime_cache_key(HF_MODEL_ID, "release-v1")
    second = runtime_cache_key(HF_MODEL_ID, "release-v2")
    assert first != second


def test_score_and_product_tabs_resolve_same_runtime(monkeypatch):
    _cached_model_runtime.clear()
    bundle = clf.ModelBundle(
        model_id=HF_MODEL_ID,
        resolved_model_id=HF_MODEL_ID,
        model_source="hosted",
        calibration_source="hosted",
        revision="main",
        tokenizer=object(),
        model=object(),
        temperature=1.6255133685583374,
        max_length=256,
    )
    monkeypatch.setattr(clf, "load_model_bundle", lambda model_id, revision: bundle)
    monkeypatch.setattr(
        clf,
        "make_predict_fn",
        lambda tokenizer, model, batch_size, temperature, max_length: (
            lambda texts: np.array([[0.1, 0.9] for _ in texts])
        ),
    )

    score_runtime = get_model_runtime(HF_MODEL_ID, "main")
    product_runtime = get_model_runtime(HF_MODEL_ID, "main")
    assert score_runtime is product_runtime


def test_calibration_temperature_and_length_reach_prediction(monkeypatch):
    _cached_model_runtime.clear()
    captured = {}
    monkeypatch.setattr(
        clf,
        "load_model_bundle",
        lambda model_id, revision: clf.ModelBundle(
            model_id=model_id,
            resolved_model_id=model_id,
            model_source="hosted",
            calibration_source="hosted",
            revision=revision,
            tokenizer=object(),
            model=object(),
            temperature=1.6255133685583374,
            max_length=256,
        ),
    )

    def make_predict_fn(tokenizer, model, batch_size, temperature, max_length):
        captured.update({
            "batch_size": batch_size,
            "temperature": temperature,
            "max_length": max_length,
        })
        return lambda texts: np.array([[0.1, 0.9] for _ in texts])

    monkeypatch.setattr(clf, "make_predict_fn", make_predict_fn)
    runtime = get_model_runtime(HF_MODEL_ID, "main")
    runtime.score_fake_probabilities(["one"])
    assert captured == {
        "batch_size": 32,
        "temperature": pytest.approx(1.6255133685583374),
        "max_length": 256,
    }


def test_score_cache_invalidation_when_runtime_key_changes(monkeypatch):
    score_tab._scores.clear()
    score_tab._model.clear()

    runtime_v1 = SimpleNamespace(
        tokenizer=object(),
        model=object(),
        predict=lambda texts: np.array([[0.1, 0.2] for _ in texts]),
        cache_key="runtime-v1",
    )
    runtime_v2 = SimpleNamespace(
        tokenizer=object(),
        model=object(),
        predict=lambda texts: np.array([[0.1, 0.9] for _ in texts]),
        cache_key="runtime-v2",
    )
    runtimes = iter((runtime_v1, runtime_v2))
    monkeypatch.setattr(score_tab, "get_model_runtime", lambda *args: next(runtimes))

    first = score_tab._scores(("test text",), "runtime-v1")
    second = score_tab._scores(("test text",), "runtime-v2")
    assert first == [pytest.approx(0.2)]
    assert second == [pytest.approx(0.9)]


def test_shap_cache_invalidation_when_runtime_key_changes(monkeypatch):
    score_tab._model.clear()
    score_tab._explainer.clear()
    score_tab._explain.clear()

    runtime_v1 = SimpleNamespace(
        tokenizer=object(),
        model=object(),
        predict=lambda texts: np.array([[0.1, 0.2] for _ in texts]),
        cache_key="runtime-v1",
    )
    runtime_v2 = SimpleNamespace(
        tokenizer=object(),
        model=object(),
        predict=lambda texts: np.array([[0.1, 0.9] for _ in texts]),
        cache_key="runtime-v2",
    )
    runtimes = iter((runtime_v1, runtime_v2))
    monkeypatch.setattr(score_tab, "get_model_runtime", lambda *args: next(runtimes))
    monkeypatch.setattr(
        score_tab.clf,
        "make_explainer",
        lambda predict, tokenizer: ("explainer", predict),
    )
    monkeypatch.setattr(
        score_tab.clf,
        "explain_tokens",
        lambda explainer, text: (
            [("test", float(explainer[1](["x"])[0, 1]))],
            float(explainer[1](["x"])[0, 1]),
        ),
    )

    first = score_tab._explain("test text", "runtime-v1")
    second = score_tab._explain("test text", "runtime-v2")
    assert first == ([("test", 0.2)], 0.2)
    assert second == ([("test", 0.9)], 0.9)


def test_missing_local_calibration_rejected_by_production_bundle(tmp_path, monkeypatch):
    transformers = SimpleNamespace(
        AutoTokenizer=SimpleNamespace(
            from_pretrained=lambda model_id, **kwargs: FakeTokenizer(model_id)
        ),
        AutoModelForSequenceClassification=SimpleNamespace(
            from_pretrained=lambda model_id, **kwargs: FakeModel(model_id)
        ),
    )
    monkeypatch.setitem(sys.modules, "transformers", transformers)

    transformers = SimpleNamespace(
        AutoTokenizer=SimpleNamespace(
            from_pretrained=lambda model_id, **kwargs: FakeTokenizer(model_id)
        ),
        AutoModelForSequenceClassification=SimpleNamespace(
            from_pretrained=lambda model_id, **kwargs: FakeModel(model_id)
        ),
    )
    monkeypatch.setitem(sys.modules, "transformers", transformers)

    with pytest.raises(RuntimeError, match="calibration.json is missing"):
        clf.load_model_bundle(str(tmp_path))


def test_invalid_local_calibration_rejected(tmp_path, monkeypatch):
    tmp_path.joinpath("calibration.json").write_text(
        json.dumps({"temperature": 0, "max_length": 256}),
        encoding="utf-8",
    )
    transformers = SimpleNamespace(
        AutoTokenizer=SimpleNamespace(
            from_pretrained=lambda model_id, **kwargs: FakeTokenizer(model_id)
        ),
        AutoModelForSequenceClassification=SimpleNamespace(
            from_pretrained=lambda model_id, **kwargs: FakeModel(model_id)
        ),
    )
    monkeypatch.setitem(sys.modules, "transformers", transformers)

    with pytest.raises(RuntimeError, match="invalid calibration"):
        clf.load_model_bundle(str(tmp_path))


def test_legacy_default_calibration_requires_explicit_opt_in(tmp_path, monkeypatch):
    transformers = SimpleNamespace(
        AutoTokenizer=SimpleNamespace(
            from_pretrained=lambda model_id, **kwargs: FakeTokenizer(model_id)
        ),
        AutoModelForSequenceClassification=SimpleNamespace(
            from_pretrained=lambda model_id, **kwargs: FakeModel(model_id)
        ),
    )
    monkeypatch.setitem(sys.modules, "transformers", transformers)

    with pytest.raises(RuntimeError, match="calibration.json is missing"):
        clf.load_model_bundle(str(tmp_path))

    bundle = clf.load_model_bundle(
        str(tmp_path),
        allow_default_calibration=True,
    )
    assert bundle.temperature == 1.0
    assert bundle.max_length == 256
    assert bundle.calibration_mode == "default_opt_in"
