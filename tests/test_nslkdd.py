"""Checks the NSL-KDD loader on a tiny hand-made file in the official column layout."""
import numpy as np
import pytest

from cybershield.nslkdd import ATTACK_TO_CLASS, load_nslkdd


def _row(proto, service, flag, label, seed):
    rng = np.random.default_rng(seed)
    nums = rng.integers(0, 5, 38).astype(float).tolist()
    nums[1] = float(rng.integers(0, 100_000))      # src_bytes: heavy-tailed -> should be log1p'd
    f = [str(nums[0]), proto, service, flag] + [str(v) for v in nums[1:]]
    assert len(f) == 41
    return ",".join(f + [label, "20"])


def _write(path, rows):
    path.write_text("\n".join(rows) + "\n")


def test_loader_maps_labels_and_avoids_leakage(tmp_path):
    train = [_row("tcp", "http", "SF", "normal", 0), _row("udp", "ftp", "S0", "neptune", 1),
             _row("tcp", "http", "SF", "satan", 2), _row("tcp", "ftp", "SF", "guess_passwd", 3),
             _row("tcp", "http", "S0", "buffer_overflow", 4), _row("udp", "http", "SF", "normal", 5)]
    test = [_row("tcp", "private", "SF", "normal", 6), _row("tcp", "http", "SF", "apache2", 7)]
    _write(tmp_path / "tr.txt", train)
    _write(tmp_path / "te.txt", test)
    Xtr, ytr, Xte, yte, sc = load_nslkdd(str(tmp_path / "tr.txt"), str(tmp_path / "te.txt"))
    assert list(ytr) == [0, 1, 2, 3, 4, 0]
    assert list(yte) == [0, 1]                      # apache2 -> dos
    assert Xtr.shape[1] == Xte.shape[1]
    assert np.allclose(Xtr.mean(0), 0, atol=1e-4)   # scaler fitted on train
    assert not np.allclose(Xte.mean(0), 0, atol=1e-4)  # ...and merely applied to test
    assert np.isfinite(Xtr).all() and np.isfinite(Xte).all()


def test_unknown_label_is_an_error_not_silently_dropped(tmp_path):
    _write(tmp_path / "a.txt", [_row("tcp", "http", "SF", "totally_new_attack", 0)])
    with pytest.raises(KeyError):
        load_nslkdd(str(tmp_path / "a.txt"), str(tmp_path / "a.txt"))


def test_taxonomy_has_no_overlaps():
    assert ATTACK_TO_CLASS["smurf"] == 1 and ATTACK_TO_CLASS["nmap"] == 2
    assert ATTACK_TO_CLASS["phf"] == 3 and ATTACK_TO_CLASS["rootkit"] == 4
