from core.common import paths


def test_a_replaced_video_empties_its_cache(tmp_path):
    v = tmp_path / "clip.mov"
    v.write_bytes(b"old")
    c = paths.fresh_cache(v, tmp_path)
    (c / "sample_dets.json").write_text("{}")
    assert (paths.fresh_cache(v, tmp_path) / "sample_dets.json").exists()       # same video: kept
    v.write_bytes(b"a new video")
    assert not (paths.fresh_cache(v, tmp_path) / "sample_dets.json").exists()   # replaced: cleared
