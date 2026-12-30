"""Runs train -> save -> load -> evaluate -> draw on toy data."""

import numpy as np
import pytest

from medgen import cli
from medgen.data import SOURCES, Split
from medgen.evaluate import evaluate_blood, evaluate_xray
from medgen.figures import make_all
from medgen.store import load_model, load_record
from medgen.train import RUNS, train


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


def test_app(trained, xray, tmp_path, monkeypatch):
    testing = pytest.importorskip("streamlit.testing.v1")
    monkeypatch.setenv("MEDGEN_MODELS", str(trained))
    monkeypatch.setenv("MEDGEN_DATA", str(tmp_path))

    def arrays(part: str, split: Split) -> dict:
        images = (split.images[..., 0] * 255).astype("uint8")
        return {f"{part}_images": images, f"{part}_labels": split.labels[:, None]}

    np.savez(
        tmp_path / SOURCES["xray"].file,
        **arrays("train", xray.train),
        **arrays("val", xray.val),
        **arrays("test", xray.test),
    )
    app = testing.AppTest.from_file("../app/streamlit_app.py", default_timeout=60).run()
    assert not app.exception
    for view in ("Morph cells", "Check an X-ray"):
        app.get_by_key("view").set_value(view).run()
        assert not app.exception
    assert "Anomaly score" in app.markdown[0].value
