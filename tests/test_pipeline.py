"""Runs train -> save -> load -> evaluate -> draw on toy data."""

import sys
from pathlib import Path

import numpy as np
import pytest

from medgen import cli
from medgen.data import SOURCES, Split
from medgen.evaluate import evaluate_blood, evaluate_xray
from medgen.figures import make_all
from medgen.store import load_model, load_record
from medgen.train import RUNS, train

APP = Path(__file__).resolve().parents[1] / "app"


@pytest.fixture(scope="module")
def trained(xray, blood, tmp_path_factory):
    root = tmp_path_factory.mktemp("models")
    for name, run in RUNS.items():
        data = xray if run.dataset == "xray" else blood
        epochs = 40 if name == "xray-ae" else 2
        train(name, data, root, epochs=epochs, batch_size=32, verbose=0)
    return root


def test_reload_gives_identical_outputs(xray, tmp_path):
    model = train("xray-ae", xray, tmp_path, epochs=1, verbose=0)
    x = xray.test.images
    np.testing.assert_allclose(
        model.encode(x), load_model("xray-ae", tmp_path).encode(x), rtol=1e-4, atol=1e-5
    )


def test_xray_models_never_see_sick_images(trained, xray):
    for name in ("xray-ae", "xray-vae"):
        assert load_record(name, trained)["config"]["train_images"] == len(xray.train.only(0))


def test_history_is_recorded(trained):
    assert len(load_record("blood-gan", trained)["history"]["val_frechet"]) == 2
    assert {"val_reconstruction", "val_kl"} <= load_record("blood-vae", trained)["history"].keys()


def test_evaluate_and_figures(trained, xray, blood, tmp_path):
    metrics = {"xray": evaluate_xray(xray, trained), "blood": evaluate_blood(blood, trained)}
    # Trained on horizontal bars only, the autoencoder must find vertical ones strange.
    assert metrics["xray"]["methods"]["ae"]["auroc"] > 0.9
    samples = metrics["blood"]["samples"]
    assert samples["real_train_images"]["frechet"] < samples["gan"]["frechet"]
    assert metrics["blood"]["label_agreement_knn"]["real_test_images"]["overall"] == 1.0

    make_all(xray, blood, metrics, trained, tmp_path)
    assert {p.name for p in tmp_path.iterdir()} == {
        "xray_errors.png",
        "xray_auroc.png",
        "blood_gan.png",
        "blood_vae.png",
        "training_curves.png",
        "gan_training.gif",
    }


def test_cli_sample(trained, tmp_path):
    out = tmp_path / "sheet.png"
    cli.main(["sample", "basophil", "-n", "5", "--models", str(trained), "--out", str(out)])
    assert out.stat().st_size > 0


def test_missing_model_says_how_to_train(tmp_path):
    with pytest.raises(FileNotFoundError, match="medgen train blood-vae"):
        load_model("blood-vae", tmp_path)


PAGES = ["overview", "generate", "morph", "xray", "results", "explained"]


@pytest.fixture
def app(trained, xray, blood, tmp_path, monkeypatch):
    testing = pytest.importorskip("streamlit.testing.v1")
    monkeypatch.setenv("MEDGEN_MODELS", str(trained))
    monkeypatch.setenv("MEDGEN_DATA", str(tmp_path))
    monkeypatch.syspath_prepend(str(APP))
    monkeypatch.delitem(sys.modules, "demo_lib", raising=False)  # it reads the paths on import

    for name, data in (("xray", xray), ("blood", blood)):
        arrays = {}
        for part in ("train", "val", "test"):
            split: Split = getattr(data, part)
            arrays[f"{part}_images"] = (split.images.squeeze() * 255).astype("uint8")
            arrays[f"{part}_labels"] = split.labels[:, None]
        np.savez(tmp_path / SOURCES[name].file, **arrays)
    return testing.AppTest.from_file(str(APP / "streamlit_app.py"), default_timeout=60).run()


@pytest.mark.parametrize("page", PAGES)
def test_app_page_runs(app, page):
    app.switch_page(f"app_pages/{page}.py").run()
    assert not app.exception
    assert app.title


def test_app_quiz_counts_answers(app):
    app.switch_page("app_pages/generate.py").run()
    app.get_by_key("pick_A").click().run()
    assert not app.exception
    assert app.session_state["quiz_tally"][1] == 1
    app.get_by_key("quiz_next").click().run()
    assert app.session_state["quiz_pick"] is None


def test_app_threshold_follows_the_slider(app):
    app.switch_page("app_pages/xray.py").run()

    def caught():
        return next(m.value for m in app.metric if m.label == "Pneumonia caught")

    strict = float(caught().rstrip("%"))
    app.get_by_key("false_alarms").set_value(50).run()
    assert not app.exception
    assert float(caught().rstrip("%")) >= strict


def test_app_example_opens_an_xray_with_its_diagnosis(app):
    app.switch_page("app_pages/xray.py").run()
    app.get_by_key("example").set_value("Pneumonia, missed").run()
    assert not app.exception
    assert app.session_state["index"] == 12
    assert any("Real diagnosis" in m.value for m in app.markdown)
