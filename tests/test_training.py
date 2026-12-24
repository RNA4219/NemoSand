"""Small binary fixtures for the optional M4 and M5 trainers."""

import struct

import pytest

np = pytest.importorskip("numpy")
from scripts import activation_data as data


@pytest.fixture
def captures(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "DS_EMBD", 1)
    monkeypatch.setattr(data, "NC_EMBD", 1)
    monkeypatch.setattr(data, "ROW_DIM", 2)
    sentinel = 0xFFFFFFFF

    def write(name, ends, *, teacher=False, rows=False):
        n = len(ends)
        path = tmp_path / name
        with path.open("wb") as f:
            f.write(struct.pack("<I", 1))
            if not teacher:
                f.write(struct.pack("<I", int(rows)))
            f.write(struct.pack("<I1sI", 1, b"s", n))
            np.arange(10, 10 + n, dtype="<i4").tofile(f)
            np.array(ends, dtype="<u4").tofile(f)
            if teacher:
                np.arange(4 * n * 4, dtype="<f2").tofile(f)
                np.arange(4 * n * 4, dtype="<f4").tofile(f)
            else:
                np.arange(6 * n * 3, dtype="<f2").tofile(f)
                if rows:
                    np.arange(2 * n * 2, dtype="<f2").tofile(f)
        return data.read_ds_bin(path) if teacher else data.read_nc_bin(path)

    ends = [sentinel, 1, 2, 4]
    return write("ds", [sentinel, 2, 3, 4], teacher=True), write("iq", ends, rows=True), write("mx", ends)


def test_align_uses_common_live_byte_ends(captures):
    result = data.align_splits(*captures)
    assert result["rows"].tolist() == [[4, 5], [6, 7]]
    assert result["x_mx"][:, 0, 0].tolist() == [6, 9]
    assert result["lo_mx"][:, 0, 0].tolist() == [30, 33]
    assert result["x_ds"][:, 0, 0].tolist() == [4, 12]
    assert result["lo_ds"][:, 0, 0].tolist() == [36, 44]
    assert result["g_ds"][:, 0].tolist() == [36, 44]
    captures[1]["s"]["r0"][2] = 0
    assert data.align_splits(*captures)["rows"].tolist() == [[6, 7]]
    captures[1]["s"]["r0"][3] = 0
    with pytest.raises(ValueError, match="No live rows"):
        data.align_splits(*captures)


@pytest.mark.parametrize("field", ["tokens", "bends"])
def test_reject_shift_even_outside_common_boundaries(captures, field):
    mx = captures[2]["s"]
    mx[field] = mx[field].copy()
    mx[field][1] += 1
    with pytest.raises(ValueError, match="token IDs or byte ends differ"):
        data.align_splits(*captures)


def test_reject_missing_rows_and_segments(captures):
    ds, _, mx = captures
    with pytest.raises(ValueError, match="missing or incomplete"):
        data.align_splits(ds, mx, mx)
    with pytest.raises(ValueError, match="same segments"):
        data.align_splits(ds, {}, mx)


def test_reject_byte_offset_mismatch_duplicate_bends_and_truncated_bin(captures, tmp_path):
    ds, iq, mx = captures
    # F-03a: 1-byte prompt prefix offset (teacher ends at 5, student ends at 4) must be rejected
    ds_shift = {"s": {**ds["s"], "bends": np.array([0xFFFFFFFF, 2, 3, 5], dtype="<u4")}}
    with pytest.raises(ValueError, match="final byte ends differ"):
        data.align_splits(ds_shift, iq, mx)

    # F-03b: duplicate non-sentinel bend in teacher must be rejected
    ds_dup = {"s": {**ds["s"], "bends": np.array([0xFFFFFFFF, 2, 2, 4], dtype="<u4")}}
    with pytest.raises(ValueError, match="non-monotonic or duplicate"):
        data.align_splits(ds_dup, iq, mx)

    # F-10: truncated binary file during trailing seek must raise ValueError
    raw_mx = (tmp_path / "mx").read_bytes()
    trunc = tmp_path / "mx_trunc"
    trunc.write_bytes(raw_mx[:-4])
    with pytest.raises(ValueError, match="truncated file"):
        data.read_nc_bin(trunc)


def test_m5_trust_region_bound_overrides_rms_floor():
    pytest.importorskip("torch")
    from scripts.train_m5_kl_adapter import trust_region_scale

    assert trust_region_scale(1.0, 1.0) == pytest.approx(0.18)
    assert trust_region_scale(0.01, 1.0) == pytest.approx(0.85)
    assert trust_region_scale(0.0, 1.0) == pytest.approx(0.55)
