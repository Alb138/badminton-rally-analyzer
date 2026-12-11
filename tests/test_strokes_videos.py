from badminton_analyzer.strokes.videos import check_video, download_matches


def test_check_video_accepts_matching_and_longer_videos():
    assert check_video(25.0, 90.0, 25, 83) == []


def test_check_video_flags_fps_and_short_videos():
    issues = check_video(50.0, 70.0, 25, 83)
    assert any("fps" in i for i in issues) and any("shorter" in i for i in issues)


def test_download_retries_then_reports(tmp_path):
    calls = {"n": 0}

    def flaky(url, out):
        calls["n"] += 1
        if calls["n"] < 2:
            raise RuntimeError("HTTP 429")
        out.write_bytes(b"x")

    status = download_matches([("m1", "u1")], tmp_path, flaky, retries=3, pause_s=0)
    assert status == {"m1": "ok"} and calls["n"] == 2


def test_download_gives_up_after_retries(tmp_path):
    def always_fails(url, out):
        raise RuntimeError("Sign in to confirm you're not a bot")

    status = download_matches([("m1", "u1")], tmp_path, always_fails, retries=2, pause_s=0)
    assert "not a bot" in status["m1"] and not (tmp_path / "m1.mp4").exists()


def test_download_skips_existing_files(tmp_path):
    (tmp_path / "m1.mp4").write_bytes(b"x")

    def boom(url, out):
        raise AssertionError("should not download")

    assert download_matches([("m1", "u1")], tmp_path, boom, pause_s=0) == {"m1": "ok"}
