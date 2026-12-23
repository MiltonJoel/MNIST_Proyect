from pathlib import Path

from mnist_nn import NeuralNetwork, evaluate, predict, train

FILES = Path(__file__).resolve().parent.parent / "Tester_Files"


def test_entrenar_y_evaluar_por_consola(tmp_path, capsys):
    cfg, w = tmp_path / "cfg.json", tmp_path / "w.npz"
    code = train.main([
        "--train", str(FILES / "mnist_train_100.csv"),
        "--epochs", "2", "--hidden", "20",
        "--config-out", str(cfg), "--weights-out", str(w),
    ])
    assert code == 0 and cfg.exists() and w.exists()
    assert NeuralNetwork.from_config(cfg, w).hnodes == 20
    assert evaluate.main(["--test", str(FILES / "mnist_train_100.csv"), "--config", str(cfg), "--weights", str(w)]) == 0
    assert "precisión" in capsys.readouterr().out


def test_epochs_invalidas(tmp_path):
    assert train.main(["--train", str(FILES / "mnist_train_100.csv"), "--epochs", "0"]) == 2


def test_predecir_imagen(capsys):
    assert predict.main([str(FILES / "foto.PNG")]) == 0
    assert "dígito: 3" in capsys.readouterr().out
