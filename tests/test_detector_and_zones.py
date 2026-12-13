from __future__ import annotations

from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from app.config import Settings, build_rtsp_url, mask_rtsp_url
from app.database import CountingLineModel, ZoneModel
from app.detector import (
    PERSON_CLASS_ID,
    EmergencyVehicleClassifier,
    HotspotTracker,
    LineCrossingMonitor,
    RedZoneMonitor,
    TrackedDetection,
    filter_excluded_tracks,
    point_in_normalized_polygon,
)
from app.main import create_app


def _make_car(track_id: int, cx: float = 0.5, y2: float = 0.5, w: int = 1000, h: int = 1000) -> TrackedDetection:
    bw = 0.1 * w
    bh = 0.1 * h
    x1 = cx * w - bw / 2
    x2 = cx * w + bw / 2
    y1 = y2 * h - bh
    return TrackedDetection(
        track_id=track_id,
        class_id=2,
        class_name="car",
        confidence=0.9,
        bbox_xyxy=(x1, y1, x2, y2 * h),
    )


def _make_person(track_id: int, cx: float = 0.5, y2: float = 0.5, w: int = 1000, h: int = 1000) -> TrackedDetection:
    bw = 0.04 * w
    bh = 0.12 * h
    x1 = cx * w - bw / 2
    x2 = cx * w + bw / 2
    y1 = y2 * h - bh
    return TrackedDetection(
        track_id=track_id,
        class_id=PERSON_CLASS_ID,
        class_name="person",
        confidence=0.85,
        bbox_xyxy=(x1, y1, x2, y2 * h),
    )


def test_rtsp_url_builder_and_masking() -> None:
    url = build_rtsp_url(
        host="192.168.68.51",
        port=554,
        channel=7,
        stream_type="main",
        user="admin",
        password="p@ss:word/1!",
    )
    assert url == "rtsp://admin:p%40ss%3Aword%2F1%21@192.168.68.51:554/h264Preview_07_main"
    assert mask_rtsp_url(url) == "rtsp://admin:***@192.168.68.51:554/h264Preview_07_main"


def test_point_in_normalized_polygon() -> None:
    square = [[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]]
    assert point_in_normalized_polygon(0.5, 0.5, square) is True
    assert point_in_normalized_polygon(0.1, 0.1, square) is False


def test_monitor_counts_and_red_zone_violation() -> None:
    monitor = RedZoneMonitor()
    zone = ZoneModel(
        id="z1",
        name="Curb Red Zone",
        points=[[0.3, 0.3], [0.7, 0.3], [0.7, 0.7], [0.3, 0.7]],
        enabled=True,
    )

    # Frame 1 & 2: car #1 and person #2 appear (min_track_frames=2)
    r1 = monitor.process_tracks(
        [_make_car(1, 0.5, 0.5), _make_person(2, 0.5, 0.5)],
        1000,
        1000,
        [zone],
        now_ts=100.0,
        dwell_seconds=10.0,
        movement_threshold=0.015,
        min_track_frames=2,
    )
    assert r1.active_cars == 1
    assert r1.active_people == 1
    assert r1.new_unique_cars == 0  # not yet at min_track_frames=2

    r2 = monitor.process_tracks(
        [_make_car(1, 0.5, 0.5), _make_person(2, 0.5, 0.5)],
        1000,
        1000,
        [zone],
        now_ts=105.0,
        dwell_seconds=10.0,
        movement_threshold=0.015,
        min_track_frames=2,
    )
    assert r2.new_unique_cars == 1
    assert r2.new_total_cars == 1
    assert r2.new_unique_people == 1
    assert r2.new_total_people == 1
    assert r2.new_violations == []

    # Frame 3 at t=111s: car #1 stationary for 11s >= 10s -> violation! Person #2 ignored for parking.
    r3 = monitor.process_tracks(
        [_make_car(1, 0.502, 0.501), _make_person(2, 0.5, 0.5)],
        1000,
        1000,
        [zone],
        now_ts=111.0,
        dwell_seconds=10.0,
        movement_threshold=0.015,
        min_track_frames=2,
    )
    assert len(r3.new_violations) == 1
    assert r3.new_violations[0].track_id == 1
    assert r3.new_violations[0].vehicle_class == "car"

    # Frame 4: same parked car must not trigger a duplicate violation
    r4 = monitor.process_tracks(
        [_make_car(1, 0.502, 0.501)],
        1000,
        1000,
        [zone],
        now_ts=120.0,
        dwell_seconds=10.0,
        movement_threshold=0.015,
        min_track_frames=2,
    )
    assert r4.new_violations == []


def test_moving_car_does_not_trigger_violation() -> None:
    monitor = RedZoneMonitor()
    zone = ZoneModel(
        id="z1",
        name="Curb Red Zone",
        points=[[0.1, 0.3], [0.9, 0.3], [0.9, 0.7], [0.1, 0.7]],
        enabled=True,
    )
    for step, cx in enumerate([0.2, 0.4, 0.6, 0.8]):
        res = monitor.process_tracks(
            [_make_car(10, cx, 0.5)],
            1000,
            1000,
            [zone],
            now_ts=step * 5.0,
            dwell_seconds=10.0,
            movement_threshold=0.015,
            min_track_frames=1,
        )
        assert res.new_violations == []


def test_hotspot_tracker() -> None:
    ht = HotspotTracker(grid_w=64, grid_h=36)
    ht.update([_make_car(1, 0.5, 0.5)], 1000, 1000)
    assert float(ht.grid.max()) > 0.5
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    rendered = ht.render_overlay(frame)
    assert rendered.shape == frame.shape
    ht.reset()
    assert float(ht.grid.max()) == 0.0


def test_api_endpoints(tmp_path: Path) -> None:
    settings = Settings(data_dir=str(tmp_path / "data"), nvr_pass="secret123")
    app = create_app(settings=settings, start_worker=False)

    with TestClient(app) as client:
        assert client.get("/").status_code == 200

        # Config masks password
        cfg_resp = client.get("/api/config")
        assert cfg_resp.status_code == 200
        cfg = cfg_resp.json()
        assert cfg["nvr_pass"] == "***"
        assert cfg["has_password"] is True
        assert cfg["nvr_channel"] == 7

        # Updating config with '***' preserves existing password
        cfg["target_fps"] = 2.0
        put_resp = client.put("/api/config", json=cfg)
        assert put_resp.status_code == 200
        assert app.state.worker.config.nvr_pass == "secret123"
        assert app.state.worker.config.target_fps == 2.0

        # Zones CRUD
        zones_payload = [
            {"id": "z1", "name": "Balcony Curb", "points": [[0.1, 0.5], [0.9, 0.5], [0.9, 0.9], [0.1, 0.9]], "enabled": True, "color": "#ef4444"}
        ]
        assert client.put("/api/zones", json=zones_payload).status_code == 200
        assert len(client.get("/api/zones").json()) == 1

        # Heatmap toggle
        t1 = client.post("/api/heatmap/toggle").json()
        assert t1["heatmap_enabled"] is True

        # Stats
        stats = client.get("/api/stats").json()
        assert "unique_cars" in stats
        assert "unique_people" in stats
        assert "hourly_traffic" in stats


def test_emergency_vehicle_classification_and_exemption() -> None:
    clf = EmergencyVehicleClassifier()
    frame = np.zeros((400, 600, 3), dtype=np.uint8)

    # 1. Normal grey car (no lightbar) -> not emergency
    frame[100:200, 50:150] = (120, 120, 120)
    normal_car = TrackedDetection(
        track_id=1, class_id=2, class_name="car", confidence=0.9, bbox_xyxy=(50, 100, 150, 200)
    )

    # 2. Police car with bright blue+red lightbar on roof (top 30%)
    frame[100:200, 200:300] = (40, 40, 40)
    frame[105:118, 225:250] = (255, 0, 0)  # bright blue (BGR)
    frame[105:118, 250:275] = (0, 0, 255)  # bright red (BGR)
    police_car = TrackedDetection(
        track_id=2, class_id=2, class_name="car", confidence=0.9, bbox_xyxy=(200, 100, 300, 200)
    )

    # 3. Fire truck (truck with vivid red body)
    frame[100:220, 350:500] = (0, 0, 220)  # vivid red (BGR)
    fire_truck = TrackedDetection(
        track_id=3, class_id=7, class_name="truck", confidence=0.9, bbox_xyxy=(350, 100, 500, 220)
    )

    clf.update_detections(frame, [normal_car, police_car, fire_truck])
    assert normal_car.is_emergency is False
    assert police_car.is_emergency is True
    assert fire_truck.is_emergency is True

    # Verify RedZoneMonitor exempts emergency vehicles when enabled
    monitor = RedZoneMonitor()
    zone = ZoneModel(
        id="z1",
        name="Curb Red Zone",
        points=[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
        enabled=True,
    )
    monitor.process_tracks(
        [police_car, fire_truck], 600, 400, [zone], now_ts=0.0, dwell_seconds=5.0, movement_threshold=0.02, min_track_frames=1
    )
    res = monitor.process_tracks(
        [police_car, fire_truck], 600, 400, [zone], now_ts=10.0, dwell_seconds=5.0, movement_threshold=0.02, min_track_frames=1
    )
    assert res.new_violations == []
    assert res.track_statuses[2]["emergency"] is True
    assert res.track_statuses[3]["emergency"] is True


def test_line_crossing_monitor_and_api(tmp_path: Path) -> None:
    lm = LineCrossingMonitor()
    line = CountingLineModel(
        id="ln1", name="Main Road", p1=[0.5, 0.2], p2=[0.5, 0.8], enabled=True
    )

    # Car 1 crosses left-to-right (0.4 -> 0.6), Car 2 crosses right-to-left (0.6 -> 0.4)
    inc1 = lm.process_tracks([_make_car(1, 0.4, 0.5), _make_car(2, 0.6, 0.5)], 1000, 1000, [line], 1.0)
    assert inc1 == {}

    inc2 = lm.process_tracks([_make_car(1, 0.6, 0.5), _make_car(2, 0.4, 0.5)], 1000, 1000, [line], 2.0)
    assert inc2 == {"ln1": (1, 1)}

    # Same cars moving further should not double-count on the same line
    inc3 = lm.process_tracks([_make_car(1, 0.7, 0.5), _make_car(2, 0.3, 0.5)], 1000, 1000, [line], 3.0)
    assert inc3 == {}

    # API CRUD for /api/lines
    settings = Settings(data_dir=str(tmp_path / "data"))
    app = create_app(settings=settings, start_worker=False)
    with TestClient(app) as client:
        put_r = client.put(
            "/api/lines",
            json=[{"id": "ln1", "name": "Main Road", "p1": [0.5, 0.2], "p2": [0.5, 0.8], "enabled": True}],
        )
        assert put_r.status_code == 200
        lines_r = client.get("/api/lines").json()
        assert len(lines_r) == 1
        assert lines_r[0]["name"] == "Main Road"

        # CSV export endpoint
        csv_r = client.get("/api/violations/export.csv")
        assert csv_r.status_code == 200
        assert "zone_name" in csv_r.text

        # Webhook test validation
        wh_r = client.post("/api/webhook/test", json={"webhook_url": ""})
        assert wh_r.status_code == 200
        assert wh_r.json()["ok"] is False


def test_exclusion_mask_filters_tracks() -> None:
    mask = ZoneModel(
        id="m1",
        name="Balcony",
        points=[[0.0, 0.7], [1.0, 0.7], [1.0, 1.0], [0.0, 1.0]],
        enabled=True,
        zone_type="exclusion",
    )
    street_car = _make_car(1, cx=0.5, y2=0.4)
    balcony_car = _make_car(2, cx=0.5, y2=0.85)
    kept = filter_excluded_tracks([street_car, balcony_car], 1000, 1000, [mask])
    assert [t.track_id for t in kept] == [1]


def test_daily_report_summary_and_endpoint(tmp_path: Path) -> None:
    from app.database import Database
    from app.stream import StreamWorker

    settings = Settings(data_dir=str(tmp_path / "data"))
    app = create_app(settings=settings, start_worker=False)
    with TestClient(app) as client:
        db: Database = app.state.db
        db.increment_stats(unique_cars=4, total_cars=7, unique_people=2, total_people=3)
        summary = db.get_daily_summary()
        assert summary["vehicles_today"] == 7
        assert summary["people_today"] == 3
        msg = StreamWorker.build_daily_report_message(summary)
        assert "Daily Car Tracker Report" in msg
        assert "**Vehicles Today:** 7" in msg

        # Empty webhook returns ok=False cleanly
        r = client.post("/api/report/daily/send", json={"webhook_url": ""})
        assert r.status_code == 200
        assert r.json()["ok"] is False

        # Successful daily report automatically resets counts
        from unittest.mock import MagicMock, patch

        mock_resp = MagicMock(status_code=204)
        with patch("requests.post", return_value=mock_resp):
            ok_r = client.post("/api/report/daily/send", json={"webhook_url": "https://discord.com/api/webhooks/test/tok"})
        assert ok_r.status_code == 200
        assert ok_r.json()["ok"] is True
        assert ok_r.json()["reset"] is True
        after = db.get_stats_state()
        assert after["total_cars"] == 0
        assert after["total_people"] == 0


def test_ground_calibration_and_birdseye(tmp_path: Path) -> None:
    from app.database import GroundCalibrationModel
    from app.detector import render_birdseye_jpeg

    settings = Settings(data_dir=str(tmp_path / "data"))
    app = create_app(settings=settings, start_worker=False)
    with TestClient(app) as client:
        assert client.get("/api/calibration").json()["calibration"] is None

        calib = {
            "points": [[0.3, 0.4], [0.6, 0.4], [0.7, 0.8], [0.2, 0.8]],
            "width_ft": 20.0,
            "length_ft": 10.0,
            "grid_step_ft": 5.0,
            "show_grid": True,
        }
        put_r = client.put("/api/calibration", json=calib)
        assert put_r.status_code == 200
        body = put_r.json()
        assert body["calibration"]["width_ft"] == 20.0
        assert len(body["ground_to_img_norm"]) == 3

        proj_r = client.post("/api/calibration/project", json={"points": [[0.5, 0.5]]})
        assert proj_r.status_code == 200
        assert len(proj_r.json()["points"]) == 1

        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        jpg = render_birdseye_jpeg(frame, GroundCalibrationModel(**calib), [], [])
        assert jpg is not None and jpg[:2] == b"\xff\xd8"

        assert client.delete("/api/calibration").status_code == 200
        assert client.get("/api/calibration").json()["calibration"] is None


def test_detect_red_curb_zones() -> None:
    import cv2
    from app.database import GroundCalibrationModel
    from app.detector import detect_red_curb_zones

    # Blank gray street -> no red curb detected
    gray_frame = np.full((360, 640, 3), 120, dtype=np.uint8)
    empty_res = detect_red_curb_zones(gray_frame)
    assert empty_res["detected"] is False
    assert empty_res["zones"] == []

    # Draw a painted red curb strip along the lower-left/bottom edge
    curb_frame = gray_frame.copy()
    cv2.line(curb_frame, (120, 260), (500, 240), (20, 20, 210), thickness=12)

    res_2d = detect_red_curb_zones(curb_frame, calib=None)
    assert res_2d["detected"] is True
    assert res_2d["used_ground_calibration"] is False
    assert len(res_2d["zones"]) == 1
    assert len(res_2d["zones"][0]["points"]) == 4

    calib = GroundCalibrationModel(
        points=[[0.3, 0.45], [0.7, 0.45], [0.85, 0.85], [0.15, 0.85]],
        width_ft=20.0,
        length_ft=15.0,
    )
    res_3d = detect_red_curb_zones(curb_frame, calib=calib)
    assert res_3d["detected"] is True
    assert res_3d["used_ground_calibration"] is True
    assert len(res_3d["zones"]) == 1
    assert len(res_3d["zones"][0]["points"]) == 4


def test_two_line_speed_estimation() -> None:
    from app.database import GroundCalibrationModel

    # Calibrate 20 ft wide rectangle aligned with normalized [0.0..1.0] -> 20 ft
    calib = GroundCalibrationModel(
        points=[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
        width_ft=20.0,
        length_ft=20.0,
    )
    lm = LineCrossingMonitor()
    ln1 = CountingLineModel(id="ln1", name="Line A", p1=[0.25, 0.0], p2=[0.25, 1.0], enabled=True)
    ln2 = CountingLineModel(id="ln2", name="Line B", p1=[0.75, 0.0], p2=[0.75, 1.0], enabled=True)

    # Car moves from x=0.1 to x=0.4 across ln1 (x=0.25) between t=0.0 and t=1.0 -> t_cross_1 = 0.5s
    lm.process_tracks([_make_car(7, 0.1, 0.5)], 1000, 1000, [ln1, ln2], now_ts=0.0, calib=calib)
    lm.process_tracks([_make_car(7, 0.4, 0.5)], 1000, 1000, [ln1, ln2], now_ts=1.0, calib=calib)
    # Car moves from x=0.4 to x=0.9 across ln2 (x=0.75) between t=1.0 and t=2.0 -> t_cross_2 = 1.7s
    # Distance = 0.5 * 20 ft = 10 ft, dt = 1.2s -> 10 / 1.2 * 0.681818 = 5.68 -> 5.7 mph
    lm.process_tracks([_make_car(7, 0.9, 0.5)], 1000, 1000, [ln1, ln2], now_ts=2.0, calib=calib)

    speeds = lm.get_track_speeds()
    assert 7 in speeds
    assert abs(speeds[7] - 5.7) <= 0.2
    summary = lm.get_speed_summary()
    assert summary["calibrated"] is True
    assert summary["samples_count"] == 1
    assert summary["last_speed_mph"] == speeds[7]
    new_events = lm.consume_new_speeds()
    assert len(new_events) == 1
    assert new_events[0]["track_id"] == 7
    assert lm.consume_new_speeds() == []

    # Holding the vehicle stationary for >= 3s clears its live speed badge while keeping summary history
    lm.process_tracks([_make_car(7, 0.9, 0.5)], 1000, 1000, [ln1, ln2], now_ts=5.5, calib=calib)
    assert 7 not in lm.get_track_speeds()
    assert lm.get_speed_summary()["samples_count"] == 1


def test_alpr_plate_normalization_and_reader() -> None:
    from unittest.mock import MagicMock

    from app.alpr import LicensePlateReader, normalize_plate_candidate

    assert normalize_plate_candidate("7ABC123") == "7ABC123"
    assert normalize_plate_candidate("CA 8XYZ-991") == "8XYZ991"
    assert normalize_plate_candidate("12345A1") == "12345A1"
    assert normalize_plate_candidate("TOYOTA") is None
    assert normalize_plate_candidate("REOLINK") is None
    assert normalize_plate_candidate("2026") is None
    assert normalize_plate_candidate("AB") is None

    reader = LicensePlateReader()
    reader._ocr = MagicMock(
        return_value=(
            [
                [[[10, 10], [90, 10], [90, 30], [10, 30]], "TESLA", 0.99],
                [[[40, 150], [140, 150], [140, 180], [40, 180]], "7XYZ-421", 0.91],
            ],
            [0.02],
        )
    )
    frame = np.zeros((300, 400, 3), dtype=np.uint8)
    plate, conf = reader.read_plate(frame, bbox_xyxy=(50, 40, 250, 260))
    assert plate == "7XYZ421"
    assert abs(conf - 0.91) < 1e-3

    # Errors in OCR never raise out of read_plate
    reader._ocr = MagicMock(side_effect=RuntimeError("mock failure"))
    assert reader.read_plate(frame) == ("", 0.0)


def test_database_license_plate_migration_and_csv(tmp_path: Path) -> None:
    import sqlite3

    from app.database import Database

    db_file = tmp_path / "legacy.db"
    conn = sqlite3.connect(str(db_file))
    conn.execute(
        """
        CREATE TABLE violations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            track_id INTEGER NOT NULL,
            zone_id TEXT NOT NULL,
            zone_name TEXT NOT NULL,
            vehicle_class TEXT NOT NULL,
            started_at TEXT NOT NULL,
            flagged_at TEXT NOT NULL,
            dwell_seconds REAL NOT NULL,
            snapshot_filename TEXT NOT NULL
        )
        """
    )
    conn.commit()
    conn.close()

    # Initializing Database should migrate violations table cleanly without losing compatibility
    migrated_db = Database(db_file)
    rec = migrated_db.add_violation(
        track_id=5,
        zone_id="z1",
        zone_name="Red Curb",
        vehicle_class="car",
        started_at="2026-11-14T20:00:00Z",
        flagged_at="2026-11-14T20:00:20Z",
        dwell_seconds=20.0,
        snapshot_filename="violation_test.jpg",
        license_plate="7ABC123",
    )
    assert rec.license_plate == "7ABC123"
    migrated_db.close()

    settings = Settings(data_dir=str(tmp_path))
    # Point test app directly to a fresh DB inside tmp_path via db_path=data_dir/tracker.db
    app = create_app(settings=settings, start_worker=False)
    with TestClient(app) as client:
        app.state.db.add_violation(
            track_id=9,
            zone_id="z1",
            zone_name="Red Curb",
            vehicle_class="car",
            started_at="2026-11-14T20:05:00Z",
            flagged_at="2026-11-14T20:05:25Z",
            dwell_seconds=25.0,
            snapshot_filename="snap_plate.jpg",
            license_plate="7ABC123",
        )
        items = client.get("/api/violations").json()
        assert len(items) == 1
        assert items[0]["license_plate"] == "7ABC123"

        csv_r = client.get("/api/violations/export.csv")
        assert csv_r.status_code == 200
        assert "license_plate" in csv_r.text
        assert "7ABC123" in csv_r.text


def test_home_assistant_publisher_and_api(tmp_path: Path, monkeypatch) -> None:
    import json as json_mod
    from unittest.mock import MagicMock, patch

    import requests

    from app.ha_integration import HomeAssistantPublisher

    monkeypatch.setenv("SUPERVISOR_TOKEN", "sup_secret_tok")
    posted: list[tuple[str, str, dict]] = []
    deleted: list[tuple[str, str]] = []

    def _fake_delete(url: str, headers: dict | None = None, timeout: int = 3):
        deleted.append((url, (headers or {}).get("Authorization", "")))
        return MagicMock(status_code=200, text="{}")

    def _fake_post(url: str, headers: dict | None = None, json: dict | None = None, timeout: int = 4):
        body = json or {}
        posted.append((url, (headers or {}).get("Authorization", ""), body))
        if url.endswith("/mobile_app/registrations"):
            return MagicMock(status_code=201, text=json_mod.dumps({"webhook_id": "wh_car_tracker_1"}))
        if "/webhook/" in url:
            if body.get("type") == "register_sensor":
                return MagicMock(status_code=201, text='{"success": true}')
            if body.get("type") == "update_sensor_states":
                items = body.get("data") or []
                return MagicMock(
                    status_code=200,
                    text=json_mod.dumps({item["unique_id"]: {"success": True} for item in items}),
                )
        return MagicMock(status_code=200, text="{}")

    settings = Settings(data_dir=str(tmp_path / "data"), nvr_pass="pw", ha_token="custom_secret")
    app = create_app(settings=settings, start_worker=False)
    with TestClient(app) as client:
        # Config masks ha_token and exposes ha_supervisor_detected
        cfg = client.get("/api/config").json()
        assert cfg["ha_token"] == "***"
        assert cfg["has_ha_token"] is True
        assert cfg["ha_supervisor_detected"] is True

        # Updating config with "***" preserves existing ha_token
        put_r = client.put("/api/config", json=cfg)
        assert put_r.status_code == 200
        assert app.state.worker.config.ha_token == "custom_secret"

        with (
            patch("requests.delete", side_effect=_fake_delete),
            patch("requests.post", side_effect=_fake_post),
            patch.object(HomeAssistantPublisher, "_polish_entities_via_ws"),
        ):
            ha_r = client.post("/api/ha/test", json={"ha_url": "", "ha_token": ""})
        assert ha_r.status_code == 200
        body = ha_r.json()
        assert body["ok"] is True
        assert body["mode"] == "supervisor"
        assert body["entities"] == 9
        assert body["device_name"] == "Car Tracker"
        assert body["device_registered"] is True

        # Device registration call used device_name="Car Tracker" and supervisor token
        reg_calls = [(u, auth, b) for u, auth, b in posted if u.endswith("/mobile_app/registrations")]
        assert len(reg_calls) == 1
        assert reg_calls[0][0] == "http://supervisor/core/api/mobile_app/registrations"
        assert reg_calls[0][1] == "Bearer sup_secret_tok"
        assert reg_calls[0][2]["device_name"] == "Car Tracker"

        # Legacy loose /api/states/* entries were deleted prior to registering entities
        del_urls = {u for u, _ in deleted}
        assert "http://supervisor/core/api/states/sensor.car_tracker_vehicles_today" in del_urls
        assert "http://supervisor/core/api/states/binary_sensor.car_tracker_red_zone_occupied" in del_urls
        assert len(del_urls) == 8

        # All 9 sensors were registered and then updated in a single batch webhook call
        reg_sensor_calls = [b["data"] for u, _, b in posted if "/webhook/wh_car_tracker_1" in u and b.get("type") == "register_sensor"]
        assert len(reg_sensor_calls) == 9
        assert any(s.get("unique_id") == "person_alerts" for s in reg_sensor_calls)
        update_calls = [b["data"] for u, _, b in posted if "/webhook/wh_car_tracker_1" in u and b.get("type") == "update_sensor_states"]
        assert len(update_calls) == 1
        assert len(update_calls[0]) == 9

        # Subsequent sync reuses saved registration without registering another device
        posted.clear()
        deleted.clear()
        with patch("requests.post", side_effect=_fake_post):
            ha_r2 = client.post("/api/ha/test", json={"ha_url": "", "ha_token": ""})
        assert ha_r2.status_code == 200
        assert ha_r2.json()["ok"] is True
        assert not deleted
        assert not any(u.endswith("/mobile_app/registrations") for u, _, _ in posted)
        assert len(posted) == 1
        assert posted[0][2]["type"] == "update_sensor_states"

    # Verify fallback to 172.30.32.2 when `supervisor` hostname fails DNS resolution
    pub = HomeAssistantPublisher()
    fallback_urls: list[str] = []

    def _fake_fallback_delete(url: str, headers: dict | None = None, timeout: int = 3):
        if url.startswith("http://supervisor"):
            raise requests.ConnectionError("DNS resolution failed")
        return MagicMock(status_code=404, text="")

    def _fake_fallback_post(url: str, headers: dict | None = None, json: dict | None = None, timeout: int = 4):
        fallback_urls.append(url)
        if url.startswith("http://supervisor"):
            raise requests.ConnectionError("DNS resolution failed")
        body = json or {}
        if url.endswith("/mobile_app/registrations"):
            return MagicMock(status_code=201, text=json_mod.dumps({"webhook_id": "wh_fallback_1"}))
        if "/webhook/" in url:
            if body.get("type") == "register_sensor":
                return MagicMock(status_code=201, text='{"success": true}')
            if body.get("type") == "update_sensor_states":
                items = body.get("data") or []
                return MagicMock(
                    status_code=200,
                    text=json_mod.dumps({item["unique_id"]: {"success": True} for item in items}),
                )
        return MagicMock(status_code=200, text="{}")

    with (
        patch("requests.delete", side_effect=_fake_fallback_delete),
        patch("requests.post", side_effect=_fake_fallback_post),
        patch.object(HomeAssistantPublisher, "_polish_entities_via_ws"),
    ):
        res = pub.publish_states({"vehicles_today": 3, "people_today": 1})
    assert res["ok"] is True
    assert res["device_name"] == "Car Tracker"
    assert any(u.startswith("http://172.30.32.2/core/api/") for u in fallback_urls)


def test_home_assistant_device_persistence_reregistration_and_fallback(tmp_path: Path, monkeypatch) -> None:
    import json as json_mod
    from unittest.mock import MagicMock, patch

    from app.database import Database
    from app.ha_integration import HomeAssistantPublisher

    monkeypatch.delenv("SUPERVISOR_TOKEN", raising=False)
    monkeypatch.delenv("HASSIO_TOKEN", raising=False)

    # Check sensor definition types carefully: None speeds -> None (null), binary_sensor -> bool
    defs = HomeAssistantPublisher.build_sensor_definitions(
        {
            "vehicles_today": 5,
            "last_speed_mph": None,
            "avg_speed_mph": None,
            "red_zone_occupied": True,
        }
    )
    by_uid = {d["unique_id"]: d for d in defs}
    assert by_uid["last_speed"]["state"] is None
    assert by_uid["avg_speed"]["state"] is None
    assert by_uid["red_zone_occupied"]["state"] is True
    assert isinstance(by_uid["red_zone_occupied"]["state"], bool)

    db = Database(tmp_path / "ha_meta.db")
    try:
        pub1 = HomeAssistantPublisher(db=db)
        reg_counter = 0
        webhook_deleted = False
        calls: list[tuple[str, str, dict]] = []

        def _post(url: str, headers: dict | None = None, json: dict | None = None, timeout: int = 4):
            nonlocal reg_counter
            body = json or {}
            calls.append((url, (headers or {}).get("Authorization", ""), body))
            if url.endswith("/mobile_app/registrations"):
                reg_counter += 1
                return MagicMock(status_code=201, text=json_mod.dumps({"webhook_id": f"wh_{reg_counter}"}))
            if f"/webhook/wh_1" in url and webhook_deleted:
                # HA Core intentionally returns 200 "" when a webhook/device has been deleted
                return MagicMock(status_code=200, text="")
            if "/webhook/" in url:
                if body.get("type") == "register_sensor":
                    return MagicMock(status_code=201, text='{"success": true}')
                if body.get("type") == "update_sensor_states":
                    items = body.get("data") or []
                    return MagicMock(
                        status_code=200,
                        text=json_mod.dumps({item["unique_id"]: {"success": True} for item in items}),
                    )
            return MagicMock(status_code=200, text="{}")

        with (
            patch("requests.delete", return_value=MagicMock(status_code=404, text="")),
            patch("requests.post", side_effect=_post),
            patch.object(HomeAssistantPublisher, "_polish_entities_via_ws"),
        ):
            r1 = pub1.publish_states(
                {"vehicles_today": 1}, ha_url="http://ha.local:8123", ha_token="tok_custom"
            )
            assert r1["ok"] is True
            assert reg_counter == 1

            # New publisher backed by the same SQLite DB reuses wh_1 across restarts
            calls.clear()
            pub2 = HomeAssistantPublisher(db=db)
            r2 = pub2.publish_states(
                {"vehicles_today": 2}, ha_url="http://ha.local:8123", ha_token="tok_custom"
            )
            assert r2["ok"] is True
            assert reg_counter == 1
            assert len(calls) == 1
            assert calls[0][0] == "http://ha.local:8123/api/webhook/wh_1"

            # Simulate user deleting Device 'Car Tracker' in HA -> webhook returns 200 empty -> auto re-registers
            webhook_deleted = True
            calls.clear()
            r3 = pub2.publish_states(
                {"vehicles_today": 3}, ha_url="http://ha.local:8123", ha_token="tok_custom"
            )
            assert r3["ok"] is True
            assert reg_counter == 2
            assert any("/webhook/wh_2" in u and b.get("type") == "update_sensor_states" for u, _, b in calls)

        # Fallback to /api/states/* if custom HA Core returns 404 for /mobile_app/registrations
        pub_fallback = HomeAssistantPublisher()
        fallback_calls: list[str] = []

        def _post_no_mobile_app(url: str, headers: dict | None = None, json: dict | None = None, timeout: int = 4):
            fallback_calls.append(url)
            if url.endswith("/mobile_app/registrations"):
                return MagicMock(status_code=404, text="404: Not Found")
            return MagicMock(status_code=200, text="{}")

        with patch("requests.post", side_effect=_post_no_mobile_app):
            r_fb = pub_fallback.publish_states(
                {"vehicles_today": 4}, ha_url="http://ha.local:8123", ha_token="tok_custom"
            )
        assert r_fb["ok"] is True
        assert r_fb["device_registered"] is False
        assert r_fb["entities"] == 9
        assert any("/api/states/sensor.car_tracker_vehicles_today" in u for u in fallback_calls)
        assert any("/api/states/sensor.car_tracker_person_alerts" in u for u in fallback_calls)
    finally:
        db.close()


def test_onnx_and_openvino_gpu_config_and_fallback() -> None:
    import sys
    import types

    from app.config import RuntimeConfig
    from app.detector import ObjectDetector

    cfg_onnx = RuntimeConfig(inference_backend="onnx")
    assert cfg_onnx.inference_backend == "onnx"
    cfg_igpu = RuntimeConfig(inference_backend="openvino_gpu")
    assert cfg_igpu.inference_backend == "openvino_gpu"

    fake_ov = types.ModuleType("openvino")

    class _FakeCore:
        available_devices = ["CPU"]

    fake_ov.Core = _FakeCore  # type: ignore[attr-defined]
    prev = sys.modules.get("openvino")
    sys.modules["openvino"] = fake_ov
    try:
        res = ObjectDetector._try_load_openvino(
            yolo_cls=object,
            model_name="yolov8n.pt",
            imgsz=640,
            models_dir=None,
            require_gpu=True,
        )
        assert res is None
    finally:
        if prev is None:
            sys.modules.pop("openvino", None)
        else:
            sys.modules["openvino"] = prev


def test_track_stabilizer_static_id_and_class_stability() -> None:
    from app.detector import TrackStabilizer

    stabilizer = TrackStabilizer()
    w, h = 1000, 1000

    def _det(
        tid: int,
        cls_id: int = 2,
        cls_name: str = "car",
        conf: float = 0.88,
        dx: float = 0.0,
        dy: float = 0.0,
    ) -> TrackedDetection:
        return TrackedDetection(
            track_id=tid,
            class_id=cls_id,
            class_name=cls_name,
            confidence=conf,
            bbox_xyxy=(400.0 + dx, 700.0 + dy, 540.0 + dx, 840.0 + dy),
        )

    # First 5 frames build stationary consensus with raw_id=1
    for i in range(5):
        out = stabilizer.stabilize([_det(1, conf=0.88, dx=float(i % 2))], w, h, now_ts=10.0 + i * 0.5, conf_threshold=0.35)
        assert len(out) == 1
        assert out[0].track_id == 1
        assert out[0].class_name == "car"

    # Frame with overlapping duplicate (car + truck) and class flip on raw_id=9 -> keeps track_id=1, class="car"
    out_dup = stabilizer.stabilize(
        [
            _det(9, cls_id=7, cls_name="truck", conf=0.72, dx=2.0),
            _det(10, cls_id=2, cls_name="car", conf=0.55, dx=3.0),
        ],
        w,
        h,
        now_ts=13.0,
        conf_threshold=0.35,
    )
    assert len(out_dup) == 1
    assert out_dup[0].track_id == 1
    assert out_dup[0].class_name == "car"

    # Confidence dip on raw_id=14 still stitches to canonical track 1
    out_dip = stabilizer.stabilize(
        [_det(14, cls_id=2, cls_name="car", conf=0.22, dx=1.0)],
        w,
        h,
        now_ts=13.5,
        conf_threshold=0.35,
    )
    assert len(out_dip) == 1
    assert out_dip[0].track_id == 1

    # 1-frame dropout (within 2.0s) coasts stationary car #1 without blinking out
    out_coast = stabilizer.stabilize([], w, h, now_ts=14.0, conf_threshold=0.35)
    assert len(out_coast) == 1
    assert out_coast[0].track_id == 1

    # After >180s absence, expired stationary track is pruned and a new vehicle gets canonical track_id=2
    out_new = stabilizer.stabilize(
        [_det(99, cls_id=2, cls_name="car", conf=0.90)],
        w,
        h,
        now_ts=200.0,
        conf_threshold=0.35,
    )
    assert len(out_new) == 1
    assert out_new[0].track_id == 2


def test_red_zone_monitor_dwell_grace_and_static_dedup() -> None:
    monitor = RedZoneMonitor()
    zone = ZoneModel(
        id="z1",
        name="Curb Red Zone",
        points=[[0.3, 0.3], [0.7, 0.3], [0.7, 0.7], [0.3, 0.7]],
        enabled=True,
    )

    # Frame 1 & 2 count car #1 inside red zone
    r1 = monitor.process_tracks(
        [_make_car(1, 0.5, 0.5)], 1000, 1000, [zone], now_ts=100.0, dwell_seconds=10.0, movement_threshold=0.015, min_track_frames=2
    )
    r2 = monitor.process_tracks(
        [_make_car(1, 0.5, 0.5)], 1000, 1000, [zone], now_ts=104.0, dwell_seconds=10.0, movement_threshold=0.015, min_track_frames=2
    )
    assert (r1.new_unique_cars + r2.new_unique_cars) == 1
    assert r2.track_statuses[1]["dwell_seconds"] == 4.0

    # Brief 1-frame dropout at t=106s (2s gap <= 5s dwell grace) preserves dwell state
    r3 = monitor.process_tracks(
        [], 1000, 1000, [zone], now_ts=106.0, dwell_seconds=10.0, movement_threshold=0.015, min_track_frames=2
    )
    assert r3.active_cars == 0

    # Car #1 reappears at t=111s -> total stationary elapsed 11s >= 10s -> triggers violation
    r4 = monitor.process_tracks(
        [_make_car(1, 0.501, 0.501)], 1000, 1000, [zone], now_ts=111.0, dwell_seconds=10.0, movement_threshold=0.015, min_track_frames=2
    )
    assert len(r4.new_violations) == 1

    # Stationary car re-appearing with a brand-new ID (#77) at same parked location within 300s must not inflate unique_cars
    r5 = monitor.process_tracks(
        [_make_car(77, 0.502, 0.502)], 1000, 1000, [zone], now_ts=120.0, dwell_seconds=10.0, movement_threshold=0.015, min_track_frames=2
    )
    r6 = monitor.process_tracks(
        [_make_car(77, 0.502, 0.502)], 1000, 1000, [zone], now_ts=121.0, dwell_seconds=10.0, movement_threshold=0.015, min_track_frames=2
    )
    assert r5.new_unique_cars == 0
    assert r6.new_unique_cars == 0
    assert r6.new_total_cars == 0


def test_line_crossing_ignores_stationary_jitter() -> None:
    lm = LineCrossingMonitor()
    line = CountingLineModel(id="ln1", name="Curb Line", p1=[0.5, 0.2], p2=[0.5, 0.8], enabled=True)

    # Parked car jittering +-0.005 back and forth across x=0.5 over 20 frames -> 0 crossings
    for i in range(20):
        cx = 0.495 if i % 2 == 0 else 0.505
        inc = lm.process_tracks([_make_car(1, cx, 0.5)], 1000, 1000, [line], now_ts=float(i + 1))
        assert inc == {}

    # Car spawning right near the line (0.495 -> 0.505 -> 0.535) only counts once committed across deadband + travel
    inc_a = lm.process_tracks([_make_car(2, 0.495, 0.5)], 1000, 1000, [line], now_ts=30.0)
    inc_b = lm.process_tracks([_make_car(2, 0.505, 0.5)], 1000, 1000, [line], now_ts=31.0)
    inc_c = lm.process_tracks([_make_car(2, 0.535, 0.5)], 1000, 1000, [line], now_ts=32.0)
    assert inc_a == {}
    assert inc_b == {}
    assert inc_c == {"ln1": (0, 1)}

    # Normal moving car (0.3 -> 0.7) counts immediately in one step
    lm.process_tracks([_make_car(3, 0.3, 0.5)], 1000, 1000, [line], now_ts=40.0)
    inc_fast = lm.process_tracks([_make_car(3, 0.7, 0.5)], 1000, 1000, [line], now_ts=41.0)
    assert inc_fast == {"ln1": (0, 1)}


def test_continuous_red_zone_dwell_and_snapshot_update(tmp_path: Path) -> None:
    import cv2

    from app.database import Database
    from app.detector import format_dwell_duration
    from app.stream import StreamWorker

    assert format_dwell_duration(0) == "0s"
    assert format_dwell_duration(45) == "45s"
    assert format_dwell_duration(135) == "2m 15s"
    assert format_dwell_duration(3912) == "1h 5m 12s"

    monitor = RedZoneMonitor()
    zone = ZoneModel(
        id="z1",
        name="Fire Lane",
        points=[[0.3, 0.3], [0.7, 0.3], [0.7, 0.7], [0.3, 0.7]],
        enabled=True,
    )

    # Car enters at t=100.0 and triggers violation at t=130.0 (30s)
    monitor.process_tracks(
        [_make_car(1, 0.5, 0.5)],
        1000,
        1000,
        [zone],
        now_ts=100.0,
        dwell_seconds=30.0,
        movement_threshold=0.015,
        min_track_frames=1,
    )
    r_flag = monitor.process_tracks(
        [_make_car(1, 0.5, 0.5)],
        1000,
        1000,
        [zone],
        now_ts=130.0,
        dwell_seconds=30.0,
        movement_threshold=0.015,
        min_track_frames=1,
    )
    assert len(r_flag.new_violations) == 1
    assert r_flag.new_violations[0].dwell_seconds == 30.0
    assert r_flag.track_statuses[1]["dwell_seconds"] == 30.0
    assert r_flag.track_statuses[1]["violation"] is True

    # Keeps counting continuously at t=145.0 (45s) and t=235.0 (135s) despite small drift inside zone
    r_45 = monitor.process_tracks(
        [_make_car(1, 0.51, 0.51)],
        1000,
        1000,
        [zone],
        now_ts=145.0,
        dwell_seconds=30.0,
        movement_threshold=0.015,
        min_track_frames=1,
    )
    assert r_45.new_violations == []
    assert r_45.track_statuses[1]["dwell_seconds"] == 45.0
    assert len(r_45.dwell_updates) == 1
    assert r_45.dwell_updates[0].completed is False
    assert r_45.dwell_updates[0].dwell_seconds == 45.0

    r_135 = monitor.process_tracks(
        [_make_car(1, 0.54, 0.52)],
        1000,
        1000,
        [zone],
        now_ts=235.0,
        dwell_seconds=30.0,
        movement_threshold=0.015,
        min_track_frames=1,
    )
    assert r_135.track_statuses[1]["dwell_seconds"] == 135.0
    assert len(r_135.dwell_updates) == 1
    assert r_135.dwell_updates[0].violation_key == (1, "z1")
    assert r_135.dwell_updates[0].dwell_seconds == 135.0
    assert r_135.dwell_updates[0].completed is False

    # Car moves outside the red zone at t=236.0 (grace) then t=239.0 (>2s visible-outside grace) -> completed with 135.0s
    r_exit1 = monitor.process_tracks(
        [_make_car(1, 0.1, 0.1)],
        1000,
        1000,
        [zone],
        now_ts=236.0,
        dwell_seconds=30.0,
        movement_threshold=0.015,
        min_track_frames=1,
        dwell_grace_seconds=5.0,
    )
    assert r_exit1.dwell_updates == []

    r_exit2 = monitor.process_tracks(
        [_make_car(1, 0.1, 0.1)],
        1000,
        1000,
        [zone],
        now_ts=239.0,
        dwell_seconds=30.0,
        movement_threshold=0.015,
        min_track_frames=1,
        dwell_grace_seconds=5.0,
    )
    assert len(r_exit2.dwell_updates) == 1
    assert r_exit2.dwell_updates[0].violation_key == (1, "z1")
    assert r_exit2.dwell_updates[0].dwell_seconds == 135.0
    assert r_exit2.dwell_updates[0].completed is True

    # SQLite dwell update + atomic snapshot re-render from clean start-of-violation JPEG buffer
    settings = Settings(data_dir=str(tmp_path / "data"))
    db = Database(settings.db_path)
    worker = StreamWorker(settings=settings, db=db)

    snap_fname = "violation_test_t1.jpg"
    snap_path = worker.snapshots_dir / snap_fname
    rec = db.add_violation(
        track_id=1,
        zone_id="z1",
        zone_name="Fire Lane",
        vehicle_class="car",
        started_at="2026-11-15T10:00:00+00:00",
        flagged_at="2026-11-15T10:00:30+00:00",
        dwell_seconds=30.0,
        snapshot_filename=snap_fname,
    )
    db.update_violation_dwell(rec.id, 135.0)
    rows = db.get_violations(limit=10)
    assert len(rows) == 1
    assert rows[0].dwell_seconds == 135.0

    clean_frame = np.zeros((360, 640, 3), dtype=np.uint8)
    ok_clean, clean_buf = cv2.imencode(".jpg", clean_frame, [cv2.IMWRITE_JPEG_QUALITY, 94])
    assert ok_clean
    snap_tracks = [_make_car(1, 0.5, 0.5, w=640, h=360)]
    entry = {
        "violation_id": rec.id,
        "orig_track_id": 1,
        "zone_id": "z1",
        "snap_path": snap_path,
        "clean_jpeg": clean_buf.tobytes(),
        "tracks": snap_tracks,
        "track_statuses": {1: {"in_red_zone": True, "dwell_seconds": 30.0, "violation": True, "zone_name": "Fire Lane"}},
        "zones": [zone],
        "counting_lines": [],
        "dwell_threshold": 30.0,
        "annotation_scale": 1.0,
    }

    assert worker._refresh_violation_snapshot(entry, 30.0) is True
    bytes_30s = snap_path.read_bytes()
    assert worker._refresh_violation_snapshot(entry, 135.0) is True
    bytes_135s = snap_path.read_bytes()

    assert snap_path.exists()
    assert bytes_135s != bytes_30s
    rendered = cv2.imread(str(snap_path))
    assert rendered is not None
    assert rendered.shape == (360, 640, 3)
    assert [p for p in worker.snapshots_dir.iterdir() if p.name.endswith(".tmp")] == []


def test_app_version_parsing_and_ui_exposure(tmp_path: Path) -> None:
    from app.config import get_app_version, parse_version_from_config_yaml
    from app.ha_integration import HomeAssistantPublisher

    cfg_dq = tmp_path / "dq.yaml"
    cfg_dq.write_text('name: "Car Tracker"\nversion: "1.2.3"\n', encoding="utf-8")
    assert parse_version_from_config_yaml(cfg_dq) == "1.2.3"

    cfg_sq = tmp_path / "sq.yaml"
    cfg_sq.write_text("version: '1.2.4'\n", encoding="utf-8")
    assert parse_version_from_config_yaml(cfg_sq) == "1.2.4"

    cfg_uq = tmp_path / "uq.yaml"
    cfg_uq.write_text("version: 1.2.5 # release\n", encoding="utf-8")
    assert parse_version_from_config_yaml(cfg_uq) == "1.2.5"

    assert parse_version_from_config_yaml(tmp_path / "missing.yaml") is None

    expected_ver = parse_version_from_config_yaml(Path("car_tracker/config.yaml"))
    assert expected_ver == "1.0.42"
    get_app_version.cache_clear()
    assert get_app_version() == expected_ver
    assert HomeAssistantPublisher.APP_VERSION == expected_ver

    settings = Settings(data_dir=str(tmp_path / "data"))
    app = create_app(settings=settings, start_worker=False)
    with TestClient(app) as client:
        stats = client.get("/api/stats").json()
        assert stats["version"] == expected_ver
        index_html = client.get("/").text
        assert 'id="appVersionBadge"' in index_html


def test_live_model_and_backend_hot_reload(tmp_path: Path, monkeypatch) -> None:
    import types
    import torch
    import ultralytics
    import app.detector as detector_mod
    import app.stream as stream_mod
    from app.config import RuntimeConfig
    from app.database import Database
    from app.detector import ObjectDetector, TrackStabilizer
    from app.stream import StreamWorker

    # 1. Verify explicit backend choice is honored even when MPS is available, and auto prefers MPS.
    class _FakeYOLO:
        def __init__(self, src: str, task: str | None = None) -> None:
            self.src = src
            self.task = task
            self.predictor = None

        def add_callback(self, *_args, **_kwargs) -> None:
            return None

    monkeypatch.setattr(ultralytics, "YOLO", _FakeYOLO)
    monkeypatch.setattr(detector_mod, "_ensure_tracker_yaml", lambda *_a, **_kw: "bytetrack.yaml")
    monkeypatch.setattr(detector_mod, "_resolve_model_source", lambda m, *_a: m)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)

    FakeOnnxModel = _FakeYOLO("cached.onnx", task="detect")
    monkeypatch.setattr(ObjectDetector, "_try_load_onnx", staticmethod(lambda *_a, **_kw: FakeOnnxModel))

    det_explicit_onnx = ObjectDetector(
        model_name="yolo11n.pt",
        imgsz=640,
        inference_backend="onnx",
        models_dir=tmp_path / "models",
    )
    assert det_explicit_onnx.backend == "onnx"
    assert det_explicit_onnx.device == "cpu"
    assert det_explicit_onnx.requested_backend == "onnx"
    assert det_explicit_onnx.fallback_note == ""

    det_auto_mps = ObjectDetector(
        model_name="yolo11n.pt",
        imgsz=640,
        inference_backend="auto",
        models_dir=tmp_path / "models",
    )
    assert det_auto_mps.backend == "mps"
    assert det_auto_mps.requested_backend == "auto"
    assert det_auto_mps.fallback_note == ""

    # Fallback note when explicit ONNX is unavailable on MPS host
    monkeypatch.setattr(ObjectDetector, "_try_load_onnx", staticmethod(lambda *_a, **_kw: None))
    det_fallback = ObjectDetector(
        model_name="yolo11n.pt",
        imgsz=640,
        inference_backend="onnx",
        models_dir=tmp_path / "models",
    )
    assert det_fallback.backend == "mps"
    assert det_fallback.requested_backend == "onnx"
    assert "ONNX unavailable" in det_fallback.fallback_note

    # Static backends must pass compiled self.imgsz to self.model.track
    recorded_track_imgsz: list[int] = []
    det_explicit_onnx.model = types.SimpleNamespace(
        predictor=None,
        track=lambda _frame, **kw: recorded_track_imgsz.append(kw["imgsz"]) or [],
    )
    det_explicit_onnx.detect_and_track(np.zeros((100, 100, 3), dtype=np.uint8), imgsz=1280, conf=0.35)
    assert recorded_track_imgsz == [640]

    # 2. Verify StreamWorker hot-reloading, TrackStabilizer continuity, in-place PyTorch imgsz update,
    #    static ONNX imgsz reload, and failure recovery without killing the stream.
    created_calls: list[tuple[str, int, str]] = []

    class _StubDetector:
        def __init__(self, model_name: str, imgsz: int, inference_backend: str, models_dir=None) -> None:
            if model_name == "broken.pt":
                raise RuntimeError("weights missing")
            created_calls.append((model_name, imgsz, inference_backend))
            self.model_name = model_name
            self.imgsz = imgsz
            self.requested_backend = inference_backend
            self.backend = "pytorch" if inference_backend == "auto" else inference_backend
            self.fallback_note = ""
            self.stabilizer = TrackStabilizer()

        def reset(self) -> None:
            self.stabilizer.reset()

    monkeypatch.setattr(stream_mod, "ObjectDetector", _StubDetector)

    settings = Settings(data_dir=str(tmp_path / "worker_data"))
    db = Database(settings.db_path)
    worker = StreamWorker(settings=settings, db=db)

    base_cfg = RuntimeConfig(yolo_model="yolov8n.pt", inference_backend="pytorch", yolo_imgsz=640)
    worker.update_config(base_cfg)
    det1 = worker._ensure_detector()
    assert det1 is not None
    assert len(created_calls) == 1

    # Bind raw ByteTrack ID 1 -> canonical ID 1 on det1 and mark stream connected
    t1 = det1.stabilizer.stabilize([_make_car(1, cx=0.5, y2=0.5)], 1000, 1000, now_ts=10.0)
    assert [d.track_id for d in t1] == [1]
    assert det1.stabilizer._raw_to_canonical == {1: 1}
    worker._set_status("connected", "")

    # Change model + backend -> reloads without dropping RTSP (_reconnect_event stays False)
    worker._reconnect_event.clear()
    cfg_onnx = base_cfg.model_copy(update={"yolo_model": "yolo11n.pt", "inference_backend": "onnx", "yolo_imgsz": 960})
    worker.update_config(cfg_onnx)
    assert not worker._reconnect_event.is_set()
    assert worker._config_wake_event.is_set()

    det2 = worker._ensure_detector()
    assert det2 is not det1
    assert len(created_calls) == 2
    assert worker._stream_status == "connected"
    assert det2.stabilizer is det1.stabilizer
    assert det2.stabilizer._raw_to_canonical == {}

    # New raw ByteTrack ID 99 at the same location re-attaches canonical ID 1
    t2 = det2.stabilizer.stabilize([_make_car(99, cx=0.5, y2=0.5)], 1000, 1000, now_ts=11.0)
    assert [d.track_id for d in t2] == [1]

    state = worker.get_live_state()
    assert state["yolo_model"] == "yolo11n.pt"
    assert state["inference_backend"] == "onnx"
    assert state["yolo_imgsz"] == 960
    assert state["model_loading"] is False
    assert state["model_error"] == ""

    # Static ONNX imgsz change triggers a full reload
    worker.update_config(cfg_onnx.model_copy(update={"yolo_imgsz": 640}))
    det3 = worker._ensure_detector()
    assert det3 is not det2
    assert len(created_calls) == 3
    assert worker.get_live_state()["yolo_imgsz"] == 640

    # Dynamic PyTorch imgsz change updates in-place without reconstructing detector
    cfg_pt = cfg_onnx.model_copy(update={"inference_backend": "pytorch", "yolo_imgsz": 640})
    worker.update_config(cfg_pt)
    det4 = worker._ensure_detector()
    assert len(created_calls) == 4
    worker.update_config(cfg_pt.model_copy(update={"yolo_imgsz": 960}))
    det4_same = worker._ensure_detector()
    assert det4_same is det4
    assert len(created_calls) == 4
    assert worker.get_live_state()["yolo_imgsz"] == 960

    # Failed model swap preserves working detector, avoids tight retry loop, and recovers on valid update
    worker.update_config(cfg_pt.model_copy(update={"yolo_model": "broken.pt"}))
    det_after_fail = worker._ensure_detector()
    assert det_after_fail is det4
    assert worker._stream_status == "connected"
    assert "broken.pt" in worker.get_live_state()["model_error"]

    # Second call with same failing config skips retrying until config changes
    assert worker._ensure_detector() is det4
    assert len(created_calls) == 4

    worker.update_config(cfg_pt.model_copy(update={"yolo_model": "yolo11s.pt"}))
    det5 = worker._ensure_detector()
    assert det5 is not det4
    assert len(created_calls) == 5
    assert worker.get_live_state()["yolo_model"] == "yolo11s.pt"
    assert worker.get_live_state()["model_error"] == ""


def test_source_summary_labels_for_protocols_and_streams(tmp_path: Path) -> None:
    from app.config import RuntimeConfig
    from app.database import Database
    from app.stream import StreamWorker

    settings = Settings(data_dir=str(tmp_path / "data"), nvr_pass="pw")
    db = Database(settings.db_path)
    worker = StreamWorker(settings=settings, db=db)

    # RTMP sub stream
    worker.update_config(RuntimeConfig(stream_mode="rtmp", nvr_stream_type="sub", nvr_pass="pw"))
    rtmp_state = worker.get_live_state()
    assert rtmp_state["stream_protocol"] == "RTMP"
    assert rtmp_state["stream_quality"] == "Sub Stream"
    assert rtmp_state["source_label"] == "RTMP • Sub Stream"
    assert rtmp_state["source"].startswith("rtmp://")
    assert "password=***" in rtmp_state["source"]

    # RTSP main stream
    worker.update_config(RuntimeConfig(stream_mode="rtsp", nvr_stream_type="main"))
    rtsp_state = worker.get_live_state()
    assert rtsp_state["stream_protocol"] == "RTSP"
    assert rtsp_state["stream_quality"] == "Main Stream"
    assert rtsp_state["source_label"] == "RTSP • Main Stream"

    # Auto mode: RTSP when connected, HTTP Snap when connected_http
    worker.update_config(RuntimeConfig(stream_mode="auto", nvr_stream_type="sub"))
    worker._set_status("connected", "")
    auto_rtsp_state = worker.get_live_state()
    assert auto_rtsp_state["source_label"] == "RTSP • Sub Stream"

    worker._set_status("connected_http", "Using HTTP Snap fallback")
    auto_http_state = worker.get_live_state()
    assert auto_http_state["stream_protocol"] == "HTTP Snap"
    assert auto_http_state["stream_quality"] == ""
    assert auto_http_state["source_label"] == "HTTP Snap"

    # Explicit HTTP Snap mode
    worker.update_config(RuntimeConfig(stream_mode="http_snap"))
    worker._set_status("connected_http", "")
    assert worker.get_live_state()["source_label"] == "HTTP Snap"

    # Local test video file
    worker.update_config(RuntimeConfig(test_video_path="/tmp/samples/driveway_clip.mp4"))
    file_state = worker.get_live_state()
    assert file_state["stream_protocol"] == "File"
    assert file_state["source_label"] == "File (driveway_clip.mp4)"

    # FastAPI GET /api/stats exposure
    app = create_app(settings=Settings(data_dir=str(tmp_path / "api_data")), start_worker=False)
    with TestClient(app) as client:
        stats = client.get("/api/stats").json()
        assert "source_label" in stats
        assert "stream_protocol" in stats
        assert "stream_quality" in stats


def test_stream_matched_input_sizing_and_resolution_hot_reload(tmp_path: Path, monkeypatch) -> None:
    import app.detector as detector_mod
    import app.stream as stream_mod
    import ultralytics
    from app.config import RuntimeConfig
    from app.database import Database
    from app.detector import ObjectDetector, TrackStabilizer, compute_optimal_input_hw
    from app.stream import StreamWorker

    assert compute_optimal_input_hw(640, 360, 960) == (384, 640)
    assert compute_optimal_input_hw(3840, 2160, 960) == (544, 960)
    assert compute_optimal_input_hw(3840, 2160, 1280) == (736, 1280)
    assert compute_optimal_input_hw(0, 0, 960) == (960, 960)

    export_calls: list[Any] = []
    loaded_sources: list[str] = []

    class _FakeYOLOExport:
        def __init__(self, src: str, task: str | None = None) -> None:
            self.src = src
            self.task = task
            self.predictor = None
            loaded_sources.append(src)

        def export(self, format: str, imgsz: Any, half: bool = False, simplify: bool = False) -> str:
            export_calls.append((self.src, format, imgsz))
            out = tmp_path / "exported_tmp.onnx"
            out.write_bytes(b"fake-onnx")
            return str(out)

        def add_callback(self, *_args, **_kwargs) -> None:
            return None

    monkeypatch.setattr(ultralytics, "YOLO", _FakeYOLOExport)
    monkeypatch.setattr(detector_mod, "_ensure_tracker_yaml", lambda *_a, **_kw: "bytetrack.yaml")
    monkeypatch.setattr(detector_mod, "_resolve_model_source", lambda m, *_a: m)

    models_dir = tmp_path / "models"
    det_rect = ObjectDetector(
        model_name="yolo26n.pt",
        imgsz=960,
        inference_backend="onnx",
        models_dir=models_dir,
        input_hw=(384, 640),
    )
    assert det_rect.backend == "onnx"
    assert det_rect.input_hw == (384, 640)
    assert det_rect.input_resolution_label == "640x384"
    assert export_calls == [("yolo26n.pt", "onnx", (384, 640))]
    assert (models_dir / "yolo26n_384x640.onnx").exists()
    assert str(models_dir / "yolo26n_384x640.onnx") in loaded_sources

    # Verify StreamWorker reloads static ONNX detector when stream resolution changes
    init_calls: list[tuple[str, int, str, tuple[int, int] | None]] = []

    class _StubResDetector:
        def __init__(
            self,
            model_name: str,
            imgsz: int,
            inference_backend: str,
            models_dir=None,
            input_hw: tuple[int, int] | None = None,
        ) -> None:
            init_calls.append((model_name, imgsz, inference_backend, input_hw))
            self.model_name = model_name
            self.imgsz = imgsz
            self.requested_backend = inference_backend
            self.backend = "onnx"
            self.fallback_note = ""
            self.input_hw = input_hw or (imgsz, imgsz)
            self.stabilizer = TrackStabilizer()

        @property
        def input_resolution_label(self) -> str:
            return f"{self.input_hw[1]}x{self.input_hw[0]}"

        def reset(self) -> None:
            self.stabilizer.reset()

    monkeypatch.setattr(stream_mod, "ObjectDetector", _StubResDetector)
    settings = Settings(data_dir=str(tmp_path / "res_worker"))
    worker = StreamWorker(settings=settings, db=Database(settings.db_path))
    worker.update_config(
        RuntimeConfig(yolo_model="yolo26n.pt", inference_backend="onnx", yolo_imgsz=960)
    )

    d_sub = worker._ensure_detector(frame_wh=(640, 360))
    assert d_sub is not None
    assert init_calls[-1] == ("yolo26n.pt", 960, "onnx", (384, 640))
    assert worker.get_live_state()["input_resolution"] == "640x384"

    # Switching to 4K main stream triggers automatic rectangular ONNX size reload (544x960)
    d_main = worker._ensure_detector(frame_wh=(3840, 2160))
    assert d_main is not d_sub
    assert init_calls[-1] == ("yolo26n.pt", 960, "onnx", (544, 960))
    assert worker.get_live_state()["input_resolution"] == "960x544"

    # D-FINE stays fixed at (640, 640) regardless of stream resolution
    worker.update_config(
        RuntimeConfig(yolo_model="dfine_n.onnx", inference_backend="onnx", yolo_imgsz=960)
    )
    d_dfine = worker._ensure_detector(frame_wh=(640, 360))
    assert d_dfine is not None
    assert init_calls[-1] == ("dfine_n.onnx", 960, "onnx", (640, 640))
    assert worker.get_live_state()["input_resolution"] == "640x640"


def test_dfine_postprocess_and_bytetrack_integration(tmp_path: Path, monkeypatch) -> None:
    import types
    import onnxruntime as ort
    import app.detector as detector_mod
    from app.detector import ObjectDetector, _DFineRunner, is_dfine_model

    assert is_dfine_model("dfine_n.onnx") is True
    assert is_dfine_model("dfine_s.onnx") is True
    assert is_dfine_model("yolo26n.pt") is False

    # 1. Verify logit decoding: sigmoid + 80-class argmax rejects non-target objects with secondary vehicle logit
    logits = np.full((1, 4, 80), -6.0, dtype=np.float32)
    logits[0, 0, 2] = 2.5   # car (~0.924) -> kept
    logits[0, 1, 0] = 1.8   # person (~0.858) -> kept
    logits[0, 2, 56] = 3.0  # chair (~0.953) primary, even with car secondary (+0.5) -> rejected
    logits[0, 2, 2] = 0.5
    logits[0, 3, 2] = -3.0  # below low_conf -> rejected

    pred_boxes = np.array(
        [
            [
                [0.50, 0.50, 0.20, 0.20],  # car -> [256, 144, 384, 216] on 640x360
                [0.25, 0.50, 0.05, 0.10],  # person -> [144, 162, 176, 198] on 640x360
                [0.80, 0.80, 0.10, 0.10],
                [0.10, 0.10, 0.10, 0.10],
            ]
        ],
        dtype=np.float32,
    )
    decoded = _DFineRunner._decode_dfine_outputs([logits, pred_boxes], frame_w=640, frame_h=360, low_conf=0.15)
    assert decoded.shape == (2, 6)
    assert [int(decoded[0, 5]), int(decoded[1, 5])] == [2, 0]
    assert np.allclose(decoded[0, :4], [256.0, 144.0, 384.0, 216.0], atol=1e-2)
    assert np.allclose(decoded[1, :4], [144.0, 162.0, 176.0, 198.0], atol=1e-2)

    # 2. End-to-end ObjectDetector + _DFineRunner + BYTETracker + TrackStabilizer using offline fake ORT session
    dummy_onnx = tmp_path / "dfine_n.onnx"
    dummy_onnx.write_bytes(b"dummy")
    monkeypatch.setattr(
        detector_mod,
        "_ensure_dfine_onnx",
        lambda *_a, **_kw: (dummy_onnx, {"size": {"height": 640, "width": 640}, "do_rescale": True, "do_normalize": False}),
    )

    feed_inputs: list[tuple[str, tuple[int, ...], float]] = []

    class _FakeORTSession:
        def __init__(self, path: str, sess_options=None, providers=None) -> None:
            self.path = path

        def get_inputs(self):
            return [types.SimpleNamespace(name="pixel_values", shape=[1, 3, 640, 640], type="tensor(float)")]

        def run(self, _out_names, feed: dict[str, np.ndarray]):
            arr = feed["pixel_values"]
            feed_inputs.append(("pixel_values", tuple(arr.shape), float(arr.max())))
            return [logits[:, :1, :], pred_boxes[:, :1, :]]

    monkeypatch.setattr(ort, "InferenceSession", _FakeORTSession)

    det = ObjectDetector(
        model_name="dfine_n.onnx",
        imgsz=960,
        inference_backend="auto",
        models_dir=tmp_path / "models",
    )
    assert det.backend == "onnx"
    assert det.input_hw == (640, 640)
    assert det.input_resolution_label == "640x640"

    frame = np.full((360, 640, 3), 255, dtype=np.uint8)
    t_ids: list[int] = []
    for i in range(3):
        tracks = det.detect_and_track(frame, imgsz=960, conf=0.35, now_ts=100.0 + i)
        assert len(tracks) == 1
        assert tracks[0].class_name == "car"
        t_ids.append(tracks[0].track_id)

    assert len(set(t_ids)) == 1
    assert feed_inputs[0][1] == (1, 3, 640, 640)
    assert abs(feed_inputs[0][2] - 1.0) <= 1e-3
    det.reset()


def test_motion_gate_throttles_static_and_preserves_red_zone_dwell(tmp_path: Path, monkeypatch) -> None:
    import app.stream as stream_mod
    from app.config import RuntimeConfig
    from app.database import Database, ZoneModel
    from app.detector import MotionGate, TrackStabilizer
    from app.stream import StreamWorker

    base = np.full((360, 640, 3), 60, dtype=np.uint8)
    excl_zone = ZoneModel(
        id="ex1",
        name="Tree Sway",
        points=[[0.0, 0.0], [0.4, 0.0], [0.4, 0.4], [0.0, 0.4]],
        enabled=True,
        zone_type="exclusion",
    )
    red_zone = ZoneModel(
        id="rz1",
        name="Curb Red Zone",
        points=[[0.25, 0.25], [0.75, 0.25], [0.75, 0.75], [0.25, 0.75]],
        enabled=True,
        zone_type="red_zone",
    )

    gate = MotionGate(cooldown_seconds=2.5)
    # First frame always infers (active)
    assert gate.should_infer(base, zones=[excl_zone, red_zone], now_mono=0.0, idle_interval=2.0) == (True, "active")
    # During cooldown window -> active
    assert gate.should_infer(base, zones=[excl_zone, red_zone], now_mono=1.5, idle_interval=2.0) == (True, "active")
    # Static frame after cooldown before idle_interval -> gated (False, "idle")
    assert gate.should_infer(base, zones=[excl_zone, red_zone], now_mono=2.6, idle_interval=2.0) == (False, "idle")
    # Periodic idle heartbeat at t=3.6 (>= 2.0s since last_infer_mono=1.5)
    assert gate.should_infer(base, zones=[excl_zone, red_zone], now_mono=3.6, idle_interval=2.0) == (True, "idle")
    assert gate.should_infer(base, zones=[excl_zone, red_zone], now_mono=4.1, idle_interval=2.0) == (False, "idle")

    # Motion exclusively inside exclusion zone must stay idle
    excl_motion = base.copy()
    excl_motion[20:100, 20:100] = 240
    assert gate.should_infer(excl_motion, zones=[excl_zone, red_zone], now_mono=4.5, idle_interval=2.0) == (False, "idle")

    # Motion in active area wakes immediately
    street_motion = base.copy()
    street_motion[180:300, 350:550] = 240
    assert gate.should_infer(street_motion, zones=[excl_zone, red_zone], now_mono=4.8, idle_interval=2.0) == (True, "active")

    # Integration with StreamWorker._process_single_frame: red-zone dwell + snapshot refresh continue while gated
    settings = Settings(data_dir=str(tmp_path / "mg_data"))
    db = Database(settings.db_path)
    db.replace_zones([red_zone])
    worker = StreamWorker(settings=settings, db=db)
    worker.update_config(
        RuntimeConfig(
            motion_gate_enabled=True,
            motion_idle_interval=5.0,
            dwell_seconds=30.0,
            movement_threshold=0.015,
            min_track_frames=1,
            ha_enabled=False,
        )
    )
    worker.motion_gate = MotionGate(cooldown_seconds=1.0)

    infer_calls = 0
    fake_now = {"wall": 1000.0, "mono": 100.0}
    monkeypatch.setattr(stream_mod.time, "time", lambda: fake_now["wall"])
    monkeypatch.setattr(stream_mod.time, "monotonic", lambda: fake_now["mono"])

    class _CountingDetector:
        model_name = "yolo26n.pt"
        imgsz = 640
        requested_backend = "onnx"
        backend = "onnx"
        fallback_note = ""
        input_resolution_label = "640x384"
        stabilizer = TrackStabilizer()

        def detect_and_track(self, _frame, imgsz=640, conf=0.35, now_ts=None):
            nonlocal infer_calls
            infer_calls += 1
            return [_make_car(1, cx=0.5, y2=0.5, w=640, h=360)]

    det = _CountingDetector()
    cfg = worker.config

    # t=1000.0 (first frame -> infers, car enters red zone)
    worker._process_single_frame(base, det, cfg, dt=0.5, publish_preview=False)
    assert infer_calls == 1

    # t=1030.0 (after idle_interval=5.0 -> runs heartbeat inference, crosses 30s -> triggers violation)
    fake_now["wall"] = 1030.0
    fake_now["mono"] = 130.0
    worker._process_single_frame(base, det, cfg, dt=0.5, publish_preview=False)
    assert infer_calls == 2
    viols = db.get_violations(limit=10)
    assert len(viols) == 1
    assert viols[0].dwell_seconds == 30.0
    snap_path = worker.snapshots_dir / viols[0].snapshot_filename
    bytes_30s = snap_path.read_bytes()

    # t=1036.0 (only 6s later, before cooldown expired? No: at t=130 heartbeat didn't set motion_until! Wait: set idle_interval=10s for clean skip)
    cfg_long_idle = cfg.model_copy(update={"motion_idle_interval": 10.0})
    fake_now["wall"] = 1036.0
    fake_now["mono"] = 136.0
    worker._process_single_frame(base, det, cfg_long_idle, dt=0.5, publish_preview=False)

    # Inference skipped on static scene, yet dwell updated to 36s in live state, SQLite, and snapshot!
    assert infer_calls == 2
    live = worker.get_live_state()
    assert live["motion_state"] == "idle"
    assert live["active_dwells"][0]["dwell_seconds"] == 36.0
    assert db.get_violations(limit=10)[0].dwell_seconds == 36.0
    assert snap_path.read_bytes() != bytes_30s


def test_ui_dialogs_settings_layout_and_tooltips(tmp_path: Path) -> None:
    import re
    from html.parser import HTMLParser

    class _DOMCollector(HTMLParser):
        def __init__(self) -> None:
            super().__init__()
            self.dialogs: dict[str, dict[str, str | None]] = {}
            self.labels_for: list[str] = []
            self.buttons_inside_label: list[str] = []
            self.buttons_by_id: dict[str, dict[str, str | None]] = {}
            self.controls_by_name: dict[str, dict[str, str | None]] = {}
            self.tip_buttons_by_for: dict[str, dict[str, str | None]] = {}
            self.tooltips: dict[str, str] = {}
            self.has_modal_backdrop = False
            self.links: list[str] = []
            self.scripts: list[str] = []
            self.select_options: dict[str, list[tuple[str, str]]] = {}
            self._in_label = False
            self._active_tip_id: str | None = None
            self._tip_depth = 0
            self._tip_parts: list[str] = []
            self._active_select_id: str | None = None
            self._active_option_val: str | None = None
            self._active_option_parts: list[str] = []

        def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
            attr = dict(attrs)
            cls_tokens = set((attr.get("class") or "").split())
            if "modal-backdrop" in cls_tokens:
                self.has_modal_backdrop = True
            if tag == "dialog" and attr.get("id"):
                self.dialogs[attr["id"]] = attr
            if tag == "link" and attr.get("href"):
                self.links.append(attr["href"])
            if tag == "script" and attr.get("src"):
                self.scripts.append(attr["src"])
            if tag == "label":
                self._in_label = True
                if attr.get("for"):
                    self.labels_for.append(attr["for"])
            if tag == "button":
                if self._in_label:
                    self.buttons_inside_label.append(attr.get("id") or attr.get("interestfor") or "btn")
                if attr.get("id"):
                    self.buttons_by_id[attr["id"]] = attr
                if "help-tip-btn" in cls_tokens and attr.get("interestfor"):
                    self.tip_buttons_by_for[attr["interestfor"]] = attr
            if tag in {"input", "select"} and attr.get("name") and attr["name"] != "violation_filter":
                self.controls_by_name[attr["name"]] = attr
            if tag == "select" and attr.get("id"):
                self._active_select_id = attr["id"]
            if tag == "option" and self._active_select_id is not None:
                self._active_option_val = attr.get("value") or ""
                self._active_option_parts = []
            if tag == "div" and attr.get("popover") == "hint" and attr.get("id"):
                self._active_tip_id = attr["id"]
                self._tip_depth = 1
                self._tip_parts = []
            elif tag == "div" and self._active_tip_id is not None:
                self._tip_depth += 1

        def handle_endtag(self, tag: str) -> None:
            if tag == "label":
                self._in_label = False
            if tag == "option" and self._active_select_id is not None and self._active_option_val is not None:
                opt_text = re.sub(r"\s+", " ", "".join(self._active_option_parts)).strip()
                self.select_options.setdefault(self._active_select_id, []).append(
                    (self._active_option_val, opt_text)
                )
                self._active_option_val = None
            if tag == "select":
                self._active_select_id = None
            if tag == "div" and self._active_tip_id is not None:
                self._tip_depth -= 1
                if self._tip_depth == 0:
                    text = re.sub(r"\s+", " ", "".join(self._tip_parts)).strip()
                    self.tooltips[self._active_tip_id] = text
                    self._active_tip_id = None

        def handle_data(self, data: str) -> None:
            if self._active_tip_id is not None:
                self._tip_parts.append(data)
            if self._active_option_val is not None:
                self._active_option_parts.append(data)

    settings = Settings(data_dir=str(tmp_path / "ui_data"))
    app = create_app(settings=settings, start_worker=False)
    with TestClient(app) as client:
        resp = client.get("/")
        assert resp.status_code == 200
        html = resp.text

    collector = _DOMCollector()
    collector.feed(html)

    assert collector.has_modal_backdrop is False
    for dialog_id in ("settingsModal", "snapshotModal", "birdseyeModal", "confirmHeatmapClearModal"):
        assert dialog_id in collector.dialogs
        attrs = collector.dialogs[dialog_id]
        assert attrs.get("closedby") == "any"
        assert attrs.get("aria-labelledby")
        assert "role" not in attrs
        assert "aria-modal" not in attrs

    assert "static/icon.png?v=34" in collector.links
    assert "static/styles.css?v=34" in collector.links
    assert "static/app.js?v=34" in collector.scripts
    for tip_id, btn_id in (
        ("tip-heatmap_toggle", "btnHeatmapToggle"),
        ("tip-heatmap_reset", "btnHeatmapReset"),
        ("tip-reset_stats", "btnResetStats"),
    ):
        assert tip_id in collector.tooltips
        assert len(collector.tooltips[tip_id]) >= 30
        btn_attrs = collector.buttons_by_id[btn_id]
        assert btn_attrs.get("interestfor") == tip_id
        assert "title" not in btn_attrs
    assert collector.controls_by_name["inference_backend"].get("aria-describedby") == "hwDiagnosticHint"
    assert 'id="btnDrawSpeedLine"' in html

    model_opts = collector.select_options["cfg-yolo_model"]
    assert len(model_opts) == 8
    for _val, opt_text in model_opts:
        assert re.match(r"^.+ — .+ \[(?:CPU|GPU|CPU/GPU) · .+ · CPU: .+\]$", opt_text), opt_text

    backend_opts = collector.select_options["cfg-inference_backend"]
    assert len(backend_opts) == 5
    for _val, opt_text in backend_opts:
        assert re.match(r"^.+ — .+ \[(?:CPU|GPU|GPU/CPU|CPU/GPU) · .+ · CPU: .+\]$", opt_text), opt_text

    app_js_txt = Path("static/app.js").read_text(encoding="utf-8")
    for sym in (
        "MODEL_CATALOG",
        "resolveModelRuntimeBadge",
        "syncModelOptionLabels",
        "formatRuntimeBackendBadge",
    ):
        assert sym in app_js_txt
    assert 'class="settings-bento"' in html
    assert "telemetry-strip" in html
    assert "tabular-nums" in Path("static/styles.css").read_text(encoding="utf-8")
    assert ".t-backend" in Path("static/styles.css").read_text(encoding="utf-8")
    assert ".t-motion" in Path("static/styles.css").read_text(encoding="utf-8")
    assert "renderStreamTelemetryHtml" in Path("static/app.js").read_text(encoding="utf-8")
    assert 'id="kpiPersonAlerts"' in html
    assert 'id="kpiUniqueCars"' not in html
    assert 'id="kpiTotalCars"' in html
    assert "People (Live / Total)" in html
    assert "kpiUniqueCars" not in app_js_txt
    assert 'id="btnDrawPersonZone"' in html
    assert 'id="btnRefreshHardware"' in html
    assert 'id="hwDiagnosticHint"' in html
    assert "Scheduled Person Watch" in html
    assert 'class="toggle-sub"' not in html
    assert collector.buttons_inside_label == []

    from PIL import Image

    with Image.open("car_tracker/icon.png") as addon_icon:
        assert addon_icon.mode == "RGBA"
        assert addon_icon.size == (256, 256)
        assert addon_icon.getpixel((0, 0))[3] == 0
        assert addon_icon.getpixel((128, 128))[3] == 255

    with Image.open("car_tracker/logo.png") as addon_logo:
        assert addon_logo.mode == "RGBA"
        assert addon_logo.size == (500, 200)
        assert addon_logo.getpixel((0, 0))[3] == 0
        assert addon_logo.getpixel((250, 100))[3] == 255

    with Image.open("static/icon.png") as web_icon:
        assert web_icon.mode == "RGBA"
        assert web_icon.size == (64, 64)

    expected_settings = [
        "nvr_host",
        "nvr_port",
        "nvr_channel",
        "nvr_stream_type",
        "stream_mode",
        "nvr_user",
        "nvr_pass",
        "test_video_path",
        "yolo_model",
        "inference_backend",
        "yolo_imgsz",
        "target_fps",
        "confidence_threshold",
        "preview_max_width",
        "annotation_scale",
        "motion_gate_enabled",
        "dwell_seconds",
        "movement_threshold",
        "speed_limit_mph",
        "speed_capture_enabled",
        "alpr_enabled",
        "exempt_emergency_vehicles",
        "emergency_min_saturation",
        "emergency_min_value",
        "emergency_strobe_swing",
        "emergency_fire_red_ratio",
        "person_zone_enabled",
        "person_zone_start_time",
        "person_zone_end_time",
        "person_zone_dwell_seconds",
        "person_zone_scope",
        "webhook_url",
        "discord_daily_threads",
        "daily_report_enabled",
        "daily_report_time",
        "ha_enabled",
        "ha_url",
        "ha_token",
    ]
    assert set(expected_settings) == set(collector.controls_by_name.keys())
    for field in expected_settings:
        ctrl = collector.controls_by_name[field]
        expected_id = f"cfg-{field}"
        tip_id = f"tip-{field}"
        assert ctrl.get("id") == expected_id
        assert expected_id in collector.labels_for
        assert tip_id in collector.tip_buttons_by_for
        tip_btn = collector.tip_buttons_by_for[tip_id]
        assert tip_btn.get("popovertarget") == tip_id
        assert tip_btn.get("popovertargetaction") == "show"
        assert tip_btn.get("aria-label")
        assert len(collector.tooltips.get(tip_id, "")) >= 30


def test_scheduled_person_zone_counter_time_windows_and_snapshots(tmp_path: Path) -> None:
    from datetime import datetime, timezone
    from types import SimpleNamespace
    from unittest.mock import patch

    from app.detector import ViolationEvent, is_within_time_window, parse_hhmm_minutes

    assert parse_hhmm_minutes("00:00") == 0
    assert parse_hhmm_minutes("05:00") == 300
    assert parse_hhmm_minutes("23:55") == 23 * 60 + 55
    assert parse_hhmm_minutes("invalid", default_minutes=120) == 120

    def utc_ts(hour: int, minute: int, second: int = 0) -> float:
        return datetime(2026, 11, 15, hour, minute, second, tzinfo=timezone.utc).timestamp()

    # Standard 00:00 -> 05:00 window
    assert is_within_time_window(utc_ts(0, 0), "00:00", "05:00", local_tz=timezone.utc) is True
    assert is_within_time_window(utc_ts(2, 30), "00:00", "05:00", local_tz=timezone.utc) is True
    assert is_within_time_window(utc_ts(4, 59), "00:00", "05:00", local_tz=timezone.utc) is True
    assert is_within_time_window(utc_ts(5, 0), "00:00", "05:00", local_tz=timezone.utc) is False
    assert is_within_time_window(utc_ts(14, 0), "00:00", "05:00", local_tz=timezone.utc) is False

    # Overnight cross-midnight window 23:00 -> 05:00
    assert is_within_time_window(utc_ts(23, 0), "23:00", "05:00", local_tz=timezone.utc) is True
    assert is_within_time_window(utc_ts(23, 59), "23:00", "05:00", local_tz=timezone.utc) is True
    assert is_within_time_window(utc_ts(3, 15), "23:00", "05:00", local_tz=timezone.utc) is True
    assert is_within_time_window(utc_ts(22, 59), "23:00", "05:00", local_tz=timezone.utc) is False
    assert is_within_time_window(utc_ts(5, 0), "23:00", "05:00", local_tz=timezone.utc) is False

    # Equal boundaries monitor 24/7
    assert is_within_time_window(utc_ts(15, 20), "00:00", "00:00", local_tz=timezone.utc) is True

    # Monitor test: person walking inside a drawn person_zone triggers counter without resetting dwell on motion
    monitor = RedZoneMonitor()
    pzone = ZoneModel(
        id="pz_front",
        name="Front Porch",
        points=[[0.1, 0.1], [0.45, 0.1], [0.45, 0.9], [0.1, 0.9]],
        enabled=True,
        color="#a855f7",
        zone_type="person_zone",
    )

    # Daytime: person inside person_zone should NOT alert or increment person_alerts
    day_res = monitor.process_tracks(
        [_make_person(1, cx=0.25, y2=0.5)],
        1000,
        1000,
        [pzone],
        now_ts=utc_ts(14, 0, 0),
        dwell_seconds=30.0,
        movement_threshold=0.015,
        min_track_frames=1,
        person_zone_enabled=True,
        person_zone_start_time="00:00",
        person_zone_end_time="05:00",
        person_zone_dwell_seconds=0.0,
        person_zone_scope="person_zones_or_frame",
        local_tz=timezone.utc,
    )
    assert day_res.new_person_alerts == 0
    assert day_res.new_violations == []

    # After hours, outside polygon: does not trigger when person_zone exists
    out_res = monitor.process_tracks(
        [_make_person(2, cx=0.75, y2=0.5)],
        1000,
        1000,
        [pzone],
        now_ts=utc_ts(2, 0, 0),
        dwell_seconds=30.0,
        movement_threshold=0.015,
        min_track_frames=1,
        person_zone_enabled=True,
        person_zone_start_time="00:00",
        person_zone_end_time="05:00",
        person_zone_dwell_seconds=2.0,
        person_zone_scope="person_zones_or_frame",
        local_tz=timezone.utc,
    )
    assert out_res.new_person_alerts == 0
    assert out_res.track_statuses[2]["in_person_zone"] is False

    # Walking inside person_zone across t=0s, t=1s (moves > movement_threshold), t=2.5s
    r0 = monitor.process_tracks(
        [_make_person(3, cx=0.20, y2=0.50)],
        1000,
        1000,
        [pzone],
        now_ts=utc_ts(2, 1, 0),
        dwell_seconds=30.0,
        movement_threshold=0.015,
        min_track_frames=1,
        person_zone_enabled=True,
        person_zone_start_time="00:00",
        person_zone_end_time="05:00",
        person_zone_dwell_seconds=2.0,
        person_zone_scope="person_zones_or_frame",
        local_tz=timezone.utc,
    )
    assert r0.new_person_alerts == 0
    assert r0.track_statuses[3]["in_person_zone"] is True
    assert r0.track_statuses[3]["person_violation"] is False

    r1 = monitor.process_tracks(
        [_make_person(3, cx=0.28, y2=0.55)],
        1000,
        1000,
        [pzone],
        now_ts=utc_ts(2, 1, 1),
        dwell_seconds=30.0,
        movement_threshold=0.015,
        min_track_frames=1,
        person_zone_enabled=True,
        person_zone_start_time="00:00",
        person_zone_end_time="05:00",
        person_zone_dwell_seconds=2.0,
        person_zone_scope="person_zones_or_frame",
        local_tz=timezone.utc,
    )
    assert r1.new_person_alerts == 0
    assert r1.track_statuses[3]["person_dwell_seconds"] == 1.0

    r2 = monitor.process_tracks(
        [_make_person(3, cx=0.36, y2=0.60)],
        1000,
        1000,
        [pzone],
        now_ts=utc_ts(2, 1, 3),
        dwell_seconds=30.0,
        movement_threshold=0.015,
        min_track_frames=1,
        person_zone_enabled=True,
        person_zone_start_time="00:00",
        person_zone_end_time="05:00",
        person_zone_dwell_seconds=2.0,
        person_zone_scope="person_zones_or_frame",
        local_tz=timezone.utc,
    )
    assert r2.new_person_alerts == 1
    assert len(r2.new_violations) == 1
    v_ev = r2.new_violations[0]
    assert v_ev.vehicle_class == "person"
    assert v_ev.zone_id == "person_zone:pz_front"
    assert v_ev.zone_name == "Front Porch"
    assert r2.track_statuses[3]["person_violation"] is True

    # Full-frame fallback when no person_zone exists
    frame_mon = RedZoneMonitor()
    full_r = frame_mon.process_tracks(
        [_make_person(7, cx=0.80, y2=0.80)],
        1000,
        1000,
        [],
        now_ts=utc_ts(1, 0, 0),
        dwell_seconds=30.0,
        movement_threshold=0.015,
        min_track_frames=1,
        person_zone_enabled=True,
        person_zone_start_time="00:00",
        person_zone_end_time="05:00",
        person_zone_dwell_seconds=0.0,
        person_zone_scope="person_zones_or_frame",
        local_tz=timezone.utc,
    )
    assert full_r.new_person_alerts == 1
    assert full_r.new_violations[0].zone_id == "person_zone:after_hours"

    # End-to-end API, snapshot generation, ALPR skip, HA payload, daily summary & stats reset
    settings = Settings(data_dir=str(tmp_path / "data"), ha_enabled=False, alpr_enabled=True)
    app = create_app(settings=settings, start_worker=False)
    with TestClient(app) as client:
        zr = client.put("/api/zones", json=[pzone.model_dump()])
        assert zr.status_code == 200
        assert zr.json()[0]["zone_type"] == "person_zone"

        cfg_get = client.get("/api/config").json()
        cfg_get.update(
            {
                "person_zone_enabled": True,
                "person_zone_start_time": "00:00",
                "person_zone_end_time": "05:00",
                "person_zone_dwell_seconds": 0.0,
                "person_zone_scope": "person_zones_or_frame",
            }
        )
        cfg_put = client.put("/api/config", json=cfg_get)
        assert cfg_put.status_code == 200
        assert cfg_put.json()["person_zone_dwell_seconds"] == 0.0
        assert cfg_put.json()["person_zone_scope"] == "person_zones_or_frame"

        worker = app.state.worker
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        p_det = _make_person(11, cx=0.25, y2=0.5, w=640, h=360)
        now_iso = datetime.now(timezone.utc).astimezone().isoformat()
        step = SimpleNamespace(
            new_person_alerts=1,
            new_violations=[
                ViolationEvent(
                    track_id=11,
                    zone_id="person_zone:pz_front",
                    zone_name="Front Porch",
                    vehicle_class="person",
                    started_at=now_iso,
                    flagged_at=now_iso,
                    dwell_seconds=2.5,
                )
            ],
            dwell_updates=[],
            track_statuses={
                11: {
                    "in_red_zone": False,
                    "dwell_seconds": 0.0,
                    "violation": False,
                    "zone_name": "Front Porch",
                    "emergency": False,
                    "in_person_zone": True,
                    "person_dwell_seconds": 2.5,
                    "person_violation": True,
                }
            },
        )
        with patch.object(worker.alpr, "read_plate", side_effect=AssertionError("ALPR should skip people")):
            worker._handle_step_events(
                frame=frame,
                w=640,
                h=360,
                tracks=[p_det],
                step=step,
                zones=[pzone],
                counting_lines=[],
                cfg=worker.config,
                speeding_events=[],
            )
        app.state.db.increment_stats(person_alerts=1, unique_people=1, total_people=1)

        viols = client.get("/api/violations").json()
        assert len(viols) == 1
        assert viols[0]["vehicle_class"] == "person"
        assert viols[0]["snapshot_filename"].startswith("person_")
        assert (worker.snapshots_dir / viols[0]["snapshot_filename"]).exists()

        stats = client.get("/api/stats").json()
        assert stats["person_alerts"] == 1
        assert stats["person_zone_enabled"] is True
        assert stats["person_zone_window"] == "00:00–05:00"

        ha_payload = worker.build_ha_payload()
        assert ha_payload["person_alerts"] == 1
        assert ha_payload["red_zone_occupied"] is False

        summary = app.state.db.get_daily_summary()
        assert summary["person_alerts_today"] == 1
        assert "Person Zone Alerts Today:** 1" in worker.build_daily_report_message(summary)

        reset_r = client.post("/api/stats/reset")
        assert reset_r.status_code == 200
        assert client.get("/api/stats").json()["person_alerts"] == 0


def test_hardware_diagnostics_dockerfile_and_thermal_priority(tmp_path: Path) -> None:
    import sys
    import types

    from app.detector import collect_hardware_diagnostics
    from app.stream import StreamWorker

    assert (
        Path("car_tracker/pyproject.toml").read_text(encoding="utf-8")
        == Path("pyproject.toml").read_text(encoding="utf-8")
    )
    assert (
        Path("car_tracker/uv.lock").read_text(encoding="utf-8")
        == Path("uv.lock").read_text(encoding="utf-8")
    )

    for df_path in (Path("car_tracker/Dockerfile"), Path("Dockerfile")):
        txt = df_path.read_text(encoding="utf-8")
        assert "FROM ubuntu:24.04" in txt
        assert "kobuk-team/intel-graphics" in txt
        assert "intel-opencl-icd" in txt
        assert "ocl-icd-libopencl1" in txt
        assert "libze-intel-gpu1" in txt
        assert "libglib2.0-0t64" in txt
        assert "libgomp1" in txt
        assert "ca-certificates" in txt
        assert "intel-media-va-driver-non-free" in txt
        assert "ffmpeg" in txt
        assert "libva-drm2" in txt
        assert "LIBVA_DRIVER_NAME=iHD" in txt
        assert "NEO_CACHE_PERSISTENT=1" in txt
        assert "yolov8n.pt" not in txt
        for line in txt.splitlines():
            if "intel-opencl-icd" in line:
                assert "|| true" not in line

    addon_df = Path("car_tracker/Dockerfile").read_text(encoding="utf-8")
    assert addon_df.index("COPY pyproject.toml uv.lock") < addon_df.index("intel-media-va-driver-non-free")
    assert addon_df.index("intel-media-va-driver-non-free") < addon_df.index("COPY config.yaml")

    # (a) Working Intel Alder Lake-N / Twin Lake (0x8086 / 0x46d1, x86 `model : 190` before `model name`)
    root_a = tmp_path / "host_a"
    cpuinfo_a = root_a / "cpuinfo"
    dmi_a = root_a / "dmi"
    pci_a = root_a / "pci" / "0000:00:02.0"
    dri_a = root_a / "dri"
    icd_a = root_a / "vendors"
    osrel_a = root_a / "os-release"
    for d in (dmi_a, pci_a, dri_a, icd_a):
        d.mkdir(parents=True, exist_ok=True)
    cpuinfo_a.write_text(
        "processor\t: 0\ncpu family\t: 6\nmodel\t\t: 190\nmodel name\t: Intel(R) N150\nflags\t\t: fpu vme avx2\n",
        encoding="utf-8",
    )
    (dmi_a / "sys_vendor").write_text("AZW\n", encoding="utf-8")
    (dmi_a / "product_name").write_text("MINI S\n", encoding="utf-8")
    (pci_a / "class").write_text("0x030000\n", encoding="utf-8")
    (pci_a / "vendor").write_text("0x8086\n", encoding="utf-8")
    (pci_a / "device").write_text("0x46d1\n", encoding="utf-8")
    (pci_a / "driver").write_text("i915\n", encoding="utf-8")
    (dri_a / "card0").write_bytes(b"")
    (dri_a / "renderD128").write_bytes(b"")
    (icd_a / "intel.icd").write_text("/usr/lib/x86_64-linux-gnu/intel-opencl/libigdrcl.so\n", encoding="utf-8")
    osrel_a.write_text('PRETTY_NAME="Ubuntu 24.04.2 LTS"\n', encoding="utf-8")

    class _FakeOvGpuCore:
        available_devices = ["CPU", "GPU"]

        @staticmethod
        def get_property(dev: str, prop: str) -> str:
            if dev == "GPU":
                return "Intel(R) UHD Graphics [0x46d1] (iGPU)"
            return "Intel(R) N150"

    class _FakeOvCpuCore:
        available_devices = ["CPU"]

        @staticmethod
        def get_property(dev: str, prop: str) -> str:
            return "Simulated CPU"

    fake_ov = types.ModuleType("openvino")
    prev_ov = sys.modules.get("openvino")
    try:
        fake_ov.Core = _FakeOvGpuCore  # type: ignore[attr-defined]
        sys.modules["openvino"] = fake_ov
        diag_a = collect_hardware_diagnostics(
            cpuinfo_path=cpuinfo_a,
            dmi_dir=dmi_a,
            pci_devices_dir=root_a / "pci",
            dri_dir=dri_a,
            opencl_vendors_dir=icd_a,
            os_release_path=osrel_a,
            run_clinfo=False,
        )
        assert diag_a["cpu_model"] == "Intel(R) N150"
        assert diag_a["gpu_available"] is True
        assert "0x46d1" in diag_a["gpu_name"]
        assert diag_a["pci_gpus"][0]["description"] == "Intel Alder Lake-N UHD Graphics"
        assert diag_a["short_fallback_reason"] == ""

        # Switch fake OpenVINO to CPU-only for failure cases (b), (c), (d)
        fake_ov.Core = _FakeOvCpuCore  # type: ignore[attr-defined]

        # (b) Missing OpenCL ICD (mirrors old Debian Trixie silent apt failure)
        empty_icd = root_a / "empty_vendors"
        empty_icd.mkdir(parents=True, exist_ok=True)
        diag_b = collect_hardware_diagnostics(
            cpuinfo_path=cpuinfo_a,
            dmi_dir=dmi_a,
            pci_devices_dir=root_a / "pci",
            dri_dir=dri_a,
            opencl_vendors_dir=empty_icd,
            os_release_path=osrel_a,
            run_clinfo=False,
        )
        assert diag_b["gpu_available"] is False
        assert "Missing Intel OpenCL ICD" in diag_b["short_fallback_reason"]
        assert "/etc/OpenCL/vendors" in diag_b["diagnosis"]

        # (c) Virtualized host without /dev/dri/renderD*
        root_vm = tmp_path / "host_vm"
        cpu_vm = root_vm / "cpuinfo"
        dmi_vm = root_vm / "dmi"
        dri_vm = root_vm / "dri"
        pci_vm = root_vm / "pci" / "0000:00:02.0"
        for d in (dmi_vm, dri_vm, pci_vm):
            d.mkdir(parents=True, exist_ok=True)
        cpu_vm.write_text(
            "model name\t: Common KVM processor\nflags\t\t: sse4_2 hypervisor\n",
            encoding="utf-8",
        )
        (dmi_vm / "sys_vendor").write_text("QEMU\n", encoding="utf-8")
        (pci_vm / "class").write_text("0x030000\n", encoding="utf-8")
        (pci_vm / "vendor").write_text("0x1234\n", encoding="utf-8")
        (pci_vm / "device").write_text("0x1111\n", encoding="utf-8")
        diag_c = collect_hardware_diagnostics(
            cpuinfo_path=cpu_vm,
            dmi_dir=dmi_vm,
            pci_devices_dir=root_vm / "pci",
            dri_dir=dri_vm,
            opencl_vendors_dir=empty_icd,
            os_release_path=osrel_a,
            run_clinfo=False,
        )
        assert diag_c["virtualized"] is True
        assert diag_c["gpu_available"] is False
        assert "VM" in diag_c["short_fallback_reason"]

        # (d) AMD GPU (OpenVINO GPU unsupported)
        root_amd = tmp_path / "host_amd"
        pci_amd = root_amd / "pci" / "0000:03:00.0"
        pci_amd.mkdir(parents=True, exist_ok=True)
        (pci_amd / "class").write_text("0x030000\n", encoding="utf-8")
        (pci_amd / "vendor").write_text("0x1002\n", encoding="utf-8")
        (pci_amd / "device").write_text("0x15e7\n", encoding="utf-8")
        diag_d = collect_hardware_diagnostics(
            cpuinfo_path=cpuinfo_a,
            dmi_dir=dmi_a,
            pci_devices_dir=root_amd / "pci",
            dri_dir=dri_a,
            opencl_vendors_dir=empty_icd,
            os_release_path=osrel_a,
            run_clinfo=False,
        )
        assert diag_d["gpu_available"] is False
        assert "AMD GPU" in diag_d["diagnosis"]
        assert "AMD GPU detected" in diag_d["short_fallback_reason"]
    finally:
        if prev_ov is None:
            sys.modules.pop("openvino", None)
        else:
            sys.modules["openvino"] = prev_ov

    # Thermal priority: prefer x86_pkg_temp over static ACPI thermal_zone0 (27.8 C)
    therm_root = tmp_path / "thermal"
    z0 = therm_root / "thermal_zone0"
    z1 = therm_root / "thermal_zone1"
    hw_root = tmp_path / "hwmon"
    z0.mkdir(parents=True)
    z1.mkdir(parents=True)
    (z0 / "type").write_text("acpitz\n", encoding="utf-8")
    (z0 / "temp").write_text("27800\n", encoding="utf-8")
    (z1 / "type").write_text("x86_pkg_temp\n", encoding="utf-8")
    (z1 / "temp").write_text("48500\n", encoding="utf-8")
    assert StreamWorker._read_cpu_temp_c(thermal_root=therm_root, hwmon_root=hw_root) == 48.5

    # End-to-end GET /api/system/hardware & ?refresh=true
    settings = Settings(data_dir=str(tmp_path / "data"), ha_enabled=False)
    app = create_app(settings=settings, start_worker=False)
    with TestClient(app) as client:
        r1 = client.get("/api/system/hardware")
        assert r1.status_code == 200
        body = r1.json()
        for key in (
            "cpu_model",
            "cpu_cores",
            "pci_gpus",
            "dri_devices",
            "opencl_icds",
            "openvino",
            "onnxruntime",
            "vaapi",
            "gpu_available",
            "diagnosis",
            "detector_runtime",
        ):
            assert key in body
        assert "video_decode" in body["detector_runtime"]
        r2 = client.get("/api/system/hardware?refresh=true")
        assert r2.status_code == 200
        assert "diagnosis" in r2.json()


def test_gpu_fp16_cache_vaapi_grab_and_alpr(tmp_path: Path, monkeypatch) -> None:
    import os
    import sys
    import threading
    import types

    import rapidocr_onnxruntime
    import torch
    import ultralytics

    import app.detector as detector_mod
    from app.alpr import LicensePlateReader
    from app.config import RuntimeConfig, Settings
    from app.database import Database
    from app.detector import (
        ObjectDetector,
        _configure_openvino_cache,
        _has_openvino_gpu,
        collect_hardware_diagnostics,
    )
    from app.stream import StreamWorker, _FFmpegVAAPICapture

    # 1. Default model is yolo26s.pt
    assert Settings().yolo_model == "yolo26s.pt"
    assert RuntimeConfig().yolo_model == "yolo26s.pt"

    # 2. OpenVINO GPU FP16 export + persistent cache + auto iGPU backend selection
    export_calls: list[dict[str, object]] = []
    loaded_dirs: list[str] = []

    class _FakeYOLO:
        def __init__(self, model_ref: str, task: str | None = None) -> None:
            self.model_ref = model_ref
            self.task = task

        def export(self, **kwargs):
            export_calls.append(dict(kwargs))
            out_dir = tmp_path / "ov_exported"
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "model.xml").write_text("<net/>", encoding="utf-8")
            (out_dir / "model.bin").write_bytes(b"\x00")
            return str(out_dir)

    set_props: list[dict[str, str]] = []

    class _FakeOvGpuCore:
        available_devices = ["CPU", "GPU"]

        def set_property(self, cfg: dict[str, str]) -> None:
            set_props.append(dict(cfg))

        @staticmethod
        def compile_model(model_path: str, device_name: str, config: dict | None = None):
            return types.SimpleNamespace(
                inputs=[
                    types.SimpleNamespace(
                        any_name="images",
                        get_partial_shape=lambda: [],
                        get_element_type=lambda: "f32",
                    )
                ]
            )

    fake_ov = types.ModuleType("openvino")
    fake_ov.Core = _FakeOvGpuCore  # type: ignore[attr-defined]
    prev_ov = sys.modules.get("openvino")
    monkeypatch.setattr(detector_mod, "_OV_GPU_PROBE_CACHE", None)
    monkeypatch.setattr(ultralytics, "YOLO", _FakeYOLO)
    monkeypatch.setattr(detector_mod, "_ensure_tracker_yaml", lambda *_a, **_kw: "bytetrack.yaml")
    monkeypatch.setattr(detector_mod, "_resolve_model_source", lambda m, *_a: m)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    try:
        sys.modules["openvino"] = fake_ov
        assert _has_openvino_gpu() is True

        monkeypatch.delenv("NEO_CACHE_DIR", raising=False)
        monkeypatch.delenv("NEO_CACHE_PERSISTENT", raising=False)
        models_dir = tmp_path / "models"
        ov_cache_dir = _configure_openvino_cache(_FakeOvGpuCore(), models_dir)
        assert os.environ.get("NEO_CACHE_PERSISTENT") == "1"
        assert os.environ.get("NEO_CACHE_DIR") == str(models_dir / "neo_cache")
        assert set_props[-1] == {"CACHE_DIR": str(ov_cache_dir)}

        # D-FINE with backend='auto' uses OpenVINO GPU with FP16 precision hint
        dfine_onnx = tmp_path / "dfine_s.onnx"
        dfine_onnx.write_bytes(b"fake-onnx")
        compile_cfgs: list[dict | None] = []

        class _FakeOvDFineCore(_FakeOvGpuCore):
            @staticmethod
            def compile_model(model_path: str, device_name: str, config: dict | None = None):
                compile_cfgs.append(config)
                return _FakeOvGpuCore.compile_model(model_path, device_name, config)

        fake_ov.Core = _FakeOvDFineCore  # type: ignore[attr-defined]
        monkeypatch.setattr(
            detector_mod,
            "_ensure_dfine_onnx",
            lambda _m, _d: (dfine_onnx, {"size": {"height": 640, "width": 640}}),
        )
        det_dfine_auto = ObjectDetector(
            model_name="dfine_s.onnx",
            imgsz=960,
            inference_backend="auto",
            models_dir=models_dir,
        )
        assert det_dfine_auto.backend == "openvino_gpu"
        assert det_dfine_auto.device == "intel:gpu"
        assert compile_cfgs[-1] == {"PERFORMANCE_HINT": "LATENCY", "INFERENCE_PRECISION_HINT": "f16"}
        fake_ov.Core = _FakeOvGpuCore  # type: ignore[attr-defined]

        def _fake_yolo_factory(ref: str, task: str | None = None):
            if task == "detect":
                loaded_dirs.append(ref)
            return _FakeYOLO(ref, task=task)

        monkeypatch.setattr(ultralytics, "YOLO", _fake_yolo_factory)
        det_gpu_auto = ObjectDetector(
            model_name="yolo26s.pt",
            imgsz=960,
            inference_backend="auto",
            models_dir=models_dir,
            input_hw=(384, 640),
        )
        assert det_gpu_auto.backend == "openvino_gpu"
        assert det_gpu_auto.device == "intel:gpu"
        assert export_calls[-1]["half"] is True
        assert loaded_dirs[-1].endswith("yolo26s_384x640_fp16_openvino_model")

        # CPU OpenVINO keeps half=False and omits _fp16 suffix
        det_cpu_ov = ObjectDetector(
            model_name="yolo26s.pt",
            imgsz=960,
            inference_backend="openvino",
            models_dir=models_dir,
            input_hw=(384, 640),
        )
        assert det_cpu_ov.backend == "openvino"
        assert export_calls[-1]["half"] is False
        assert loaded_dirs[-1].endswith("yolo26s_384x640_openvino_model")

        # _desired_detector_key with auto backend + Intel GPU uses stream-matched rectangular sizing
        key = StreamWorker._desired_detector_key(
            RuntimeConfig(yolo_model="yolo26s.pt", inference_backend="auto", yolo_imgsz=960),
            frame_wh=(640, 360),
        )
        assert key == ("yolo26s.pt", (384, 640), "auto")
    finally:
        monkeypatch.setattr(detector_mod, "_OV_GPU_PROBE_CACHE", None)
        if prev_ov is None:
            sys.modules.pop("openvino", None)
        else:
            sys.modules["openvino"] = prev_ov

    # 3. _FFmpegVAAPICapture synthetic pipe stream: dims parse, grab/retrieve, EOF, release & failure fallback
    synth_script = (
        "import sys, time; "
        "sys.stderr.write('Input #0, rtsp:\\n  Stream #0:0: Video: h264, vaapi_vld, 64x48, 15 fps\\n'); "
        "sys.stderr.flush(); "
        "[sys.stdout.buffer.write(bytes([v]) * (64 * 48 * 3)) for v in (11, 22, 33)]; "
        "sys.stdout.buffer.flush(); "
        "time.sleep(0.15)"
    )
    cap = _FFmpegVAAPICapture(
        "rtsp://example/stream",
        ffmpeg_cmd=[sys.executable, "-c", synth_script],
    )
    assert cap.open(timeout=4.0) is True
    assert cap.isOpened() is True
    read_vals: list[int] = []
    for _ in range(3):
        assert cap.grab() is True
        ok_ret, frm = cap.retrieve()
        assert ok_ret is True
        assert frm is not None and frm.shape == (48, 64, 3)
        read_vals.append(int(frm[0, 0, 0]))
    assert read_vals == [11, 22, 33]
    assert cap.grab() is False
    cap.release()

    fail_cap = _FFmpegVAAPICapture(
        "rtsp://example/fail",
        ffmpeg_cmd=[sys.executable, "-c", "import sys; sys.stderr.write('No VA-API\\n'); sys.exit(1)"],
    )
    assert fail_cap.open(timeout=2.0) is False
    fail_cap.release()

    # 4. VA-API node discovery & diagnostics check
    va_root = tmp_path / "va_sys"
    dri_va = va_root / "dri"
    drv_dir = va_root / "drv"
    dri_va.mkdir(parents=True)
    drv_dir.mkdir(parents=True)
    render_file = dri_va / "renderD128"
    render_file.write_bytes(b"")
    (drv_dir / "iHD_drv_video.so").write_bytes(b"")
    assert (
        StreamWorker._find_vaapi_render_node(
            dri_dir=dri_va,
            driver_dirs=(drv_dir,),
            ffmpeg_bin="/usr/bin/ffmpeg",
            platform_name="linux",
        )
        == str(render_file)
    )
    diag_va = collect_hardware_diagnostics(
        dri_dir=dri_va,
        vaapi_driver_dirs=(drv_dir,),
        ffmpeg_bin="/usr/bin/ffmpeg",
        run_clinfo=False,
    )
    assert diag_va["vaapi"]["driver"] == "iHD_drv_video.so"
    assert diag_va["vaapi"]["ready"] is True

    # 5. Demand-driven _consume_live_capture_loop: grab() on every packet, retrieve() throttled when not needed
    db = Database(tmp_path / "grab.db")
    worker = StreamWorker(settings=Settings(data_dir=str(tmp_path / "grab_data"), ha_enabled=False), db=db)
    worker.update_config(RuntimeConfig(target_fps=2.0, motion_gate_enabled=True))
    worker._last_viewer_ts = 0.0

    class _CountingGrabCap:
        def __init__(self, total: int) -> None:
            self.total = total
            self.idx = 0
            self.grabs = 0
            self.retrieves = 0
            self.released = False

        def grab(self) -> bool:
            if self.idx >= self.total:
                return False
            self.grabs += 1
            self.idx += 1
            return True

        def retrieve(self) -> tuple[bool, np.ndarray]:
            self.retrieves += 1
            return (True, np.full((32, 32, 3), self.idx, dtype=np.uint8))

        def release(self) -> None:
            self.released = True

    counting_cap = _CountingGrabCap(total=8)
    rtsp_state: dict[str, object] = {"frame": None, "seq": 0, "alive": True}
    rtsp_lock = threading.Lock()
    stop_ev = threading.Event()
    worker._consume_live_capture_loop(counting_cap, rtsp_state, rtsp_lock, stop_ev)
    assert counting_cap.grabs == 8
    assert counting_cap.retrieves == 1
    assert counting_cap.released is True
    assert rtsp_state["seq"] == 1

    # 6. LicensePlateReader thread caps, roof trim, and 4K crop cap
    rapid_kwargs: list[dict[str, object]] = []
    monkeypatch.setattr(
        rapidocr_onnxruntime,
        "RapidOCR",
        lambda **kw: rapid_kwargs.append(dict(kw)) or "fake_ocr",
    )
    lpr = LicensePlateReader()
    assert lpr._ensure_ocr() == "fake_ocr"
    assert rapid_kwargs == [{"intra_op_num_threads": min(2, max(1, os.cpu_count() or 2)), "inter_op_num_threads": 1, "use_cls": False}]

    # Tall 4K vehicle crop: top 15% (1000..1150) trimmed out, width > 960 downscaled to 960
    uhd_frame = np.zeros((2160, 3840, 3), dtype=np.uint8)
    uhd_frame[1000:1140, :] = 255  # roof area (white)
    crop_4k = LicensePlateReader.crop_vehicle_region(uhd_frame, (200, 1000, 2200, 2000))
    assert crop_4k.shape[1] == 960
    assert int(crop_4k[0].mean()) == 0


def test_line_roles_count_only_vs_speed_only(tmp_path: Path, monkeypatch) -> None:
    import sqlite3

    import cv2

    from app.database import Database, GroundCalibrationModel
    from app.detector import annotate_frame
    from app.stream import StreamWorker

    # 1. Legacy SQLite table without line_role column migrates cleanly to line_role='both'
    legacy_db_path = tmp_path / "legacy_lines.db"
    conn = sqlite3.connect(str(legacy_db_path))
    conn.execute(
        """
        CREATE TABLE counting_lines (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            p1_json TEXT NOT NULL,
            p2_json TEXT NOT NULL,
            enabled INTEGER NOT NULL DEFAULT 1,
            color TEXT NOT NULL DEFAULT '#38bdf8',
            count_a_to_b INTEGER NOT NULL DEFAULT 0,
            count_b_to_a INTEGER NOT NULL DEFAULT 0
        )
        """
    )
    conn.execute(
        "INSERT INTO counting_lines (id, name, p1_json, p2_json, enabled, color, count_a_to_b, count_b_to_a) "
        "VALUES ('jasper', 'Jasper', '[0.1, 0.0]', '[0.1, 1.0]', 1, '#38bdf8', 5, 2)"
    )
    conn.commit()
    conn.close()

    legacy_db = Database(legacy_db_path)
    migrated = legacy_db.get_counting_lines()
    assert len(migrated) == 1
    assert migrated[0].line_role == "both"
    assert (migrated[0].count_a_to_b, migrated[0].count_b_to_a) == (5, 2)
    legacy_db.close()

    # 2. Count-only line + two Speed-only lines remain strictly decoupled
    calib = GroundCalibrationModel(
        points=[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
        width_ft=40.0,
        length_ft=20.0,
    )
    ln_jasper = CountingLineModel(
        id="jasper",
        name="Jasper",
        p1=[0.15, 0.0],
        p2=[0.15, 1.0],
        enabled=True,
        line_role="count",
    )
    ln_speed1 = CountingLineModel(
        id="sp1",
        name="Speed 1",
        p1=[0.40, 0.0],
        p2=[0.40, 1.0],
        enabled=True,
        color="#f59e0b",
        line_role="speed",
    )
    ln_speed2 = CountingLineModel(
        id="sp2",
        name="Speed 2",
        p1=[0.80, 0.0],
        p2=[0.80, 1.0],
        enabled=True,
        color="#f59e0b",
        line_role="speed",
    )
    lines = [ln_jasper, ln_speed1, ln_speed2]

    lm = LineCrossingMonitor()
    # Car 1 crosses Jasper left-to-right (count only), then Speed 1 (0.40) and Speed 2 (0.80 -> 16 ft apart)
    lm.process_tracks([_make_car(1, 0.05, 0.5)], 1000, 1000, lines, now_ts=0.0, calib=calib)
    inc_j = lm.process_tracks([_make_car(1, 0.25, 0.5)], 1000, 1000, lines, now_ts=1.0, calib=calib)
    assert inc_j == {"jasper": (0, 1)}

    inc_s1 = lm.process_tracks([_make_car(1, 0.55, 0.5)], 1000, 1000, lines, now_ts=2.0, calib=calib)
    assert inc_s1 == {}
    # Crossing Jasper + Speed 1 must NEVER produce a bogus speed between them
    assert lm.consume_new_speeds() == []
    assert 1 not in lm.get_track_speeds()

    inc_s2 = lm.process_tracks([_make_car(1, 0.90, 0.5)], 1000, 1000, lines, now_ts=3.0, calib=calib)
    assert inc_s2 == {}
    speeds = lm.get_track_speeds()
    assert 1 in speeds
    ev = lm.consume_new_speeds()
    assert len(ev) == 1
    assert ev[0]["from_line"] == "Speed 1"
    assert ev[0]["to_line"] == "Speed 2"

    # Car 2 crosses Jasper in reverse direction (right-to-left) then stops at Speed 1: no speed emitted
    lm.process_tracks([_make_car(2, 0.50, 0.5)], 1000, 1000, lines, now_ts=4.0, calib=calib)
    inc_rev = lm.process_tracks([_make_car(2, 0.05, 0.5)], 1000, 1000, lines, now_ts=5.0, calib=calib)
    assert inc_rev == {"jasper": (1, 0)}
    assert lm.consume_new_speeds() == []

    # 3. Switching an existing line with counts via PUT /api/lines to speed clears counts & excludes daily report
    settings = Settings(data_dir=str(tmp_path / "api_data"), ha_enabled=False)
    app = create_app(settings=settings, start_worker=False)
    with TestClient(app) as client:
        r_put = client.put(
            "/api/lines",
            json=[
                {
                    "id": "tl1",
                    "name": "Traffic Line 1",
                    "p1": [0.4, 0.2],
                    "p2": [0.4, 0.8],
                    "enabled": True,
                    "color": "#38bdf8",
                    "count_a_to_b": 12,
                    "count_b_to_a": 18,
                    "line_role": "count",
                },
                {
                    "id": "jasper",
                    "name": "Jasper",
                    "p1": [0.7, 0.2],
                    "p2": [0.7, 0.8],
                    "enabled": True,
                    "color": "#38bdf8",
                    "count_a_to_b": 20,
                    "count_b_to_a": 7,
                    "line_role": "count",
                },
            ],
        )
        assert r_put.status_code == 200
        assert r_put.json()[0]["count_a_to_b"] == 12

        # Convert Traffic Line 1 to speed-only -> stored crossing counters reset to 0/0
        r_put2 = client.put(
            "/api/lines",
            json=[
                {
                    "id": "tl1",
                    "name": "Traffic Line 1",
                    "p1": [0.4, 0.2],
                    "p2": [0.4, 0.8],
                    "enabled": True,
                    "color": "#f59e0b",
                    "count_a_to_b": 12,
                    "count_b_to_a": 18,
                    "line_role": "speed",
                },
                {
                    "id": "jasper",
                    "name": "Jasper",
                    "p1": [0.7, 0.2],
                    "p2": [0.7, 0.8],
                    "enabled": True,
                    "color": "#38bdf8",
                    "line_role": "count",
                },
            ],
        )
        assert r_put2.status_code == 200
        body2 = r_put2.json()
        assert body2[0]["line_role"] == "speed"
        assert (body2[0]["count_a_to_b"], body2[0]["count_b_to_a"]) == (0, 0)
        assert (body2[1]["count_a_to_b"], body2[1]["count_b_to_a"]) == (20, 7)

        summary = app.state.db.get_daily_summary()
        report_msg = StreamWorker.build_daily_report_message(summary)
        assert "Jasper" in report_msg
        assert "Traffic Line 1" not in report_msg

        index_html = client.get("/").text
        assert 'id="btnDrawSpeedLine"' in index_html

    # 4. annotate_frame labels Speed-only lines as 'SPEED: <name>' (dashed) without counts
    drawn_labels: list[str] = []
    orig_put_text = cv2.putText

    def _spy_put_text(img, text, org, fontFace, fontScale, color, *args, **kwargs):
        drawn_labels.append(str(text))
        return orig_put_text(img, text, org, fontFace, fontScale, color, *args, **kwargs)

    monkeypatch.setattr(cv2, "putText", _spy_put_text)
    canvas = np.zeros((360, 640, 3), dtype=np.uint8)
    annotate_frame(
        frame=canvas,
        tracks=[],
        track_statuses={},
        zones=[],
        dwell_threshold=15.0,
        counting_lines=[
            CountingLineModel(
                id="sp",
                name="Radar 1",
                p1=[0.2, 0.5],
                p2=[0.8, 0.5],
                enabled=True,
                color="#38bdf8",
                count_a_to_b=4,
                count_b_to_a=5,
                line_role="speed",
            ),
            CountingLineModel(
                id="ct",
                name="Jasper",
                p1=[0.2, 0.8],
                p2=[0.8, 0.8],
                enabled=True,
                color="#38bdf8",
                count_a_to_b=20,
                count_b_to_a=7,
                line_role="count",
            ),
        ],
    )
    assert "SPEED: Radar 1" in drawn_labels
    assert "Jasper: 27 (20/7)" in drawn_labels
    assert not any(lbl.startswith("Radar 1:") for lbl in drawn_labels)


def test_cumulative_heatmap_persistence_motion_trails_and_reset_sync(
    tmp_path: Path, monkeypatch
) -> None:
    from types import SimpleNamespace

    import pytest

    # 1. Zero decay across 500 empty frames + continuous horizontal trail without bridging huge jumps
    heatmap_file = tmp_path / "data" / "heatmap.npy"
    ht = HotspotTracker(grid_w=160, grid_h=90, storage_path=heatmap_file)
    assert ht.decay == 1.0

    # Moving car #10 across horizontal path x: 0.10 -> 0.40 at y=0.50
    for step, x in enumerate((0.10, 0.25, 0.40)):
        ht.update([_make_car(10, x, 0.50)], 1000, 1000, now_ts=100.0 + step * 0.2)

    mid_y = round(0.50 * (ht.grid_h - 1))
    mid_x = round(0.25 * (ht.grid_w - 1))
    seg_x = round(0.32 * (ht.grid_w - 1))
    assert float(ht.grid[mid_y, seg_x]) > 0.0
    assert float(ht.grid[mid_y, mid_x]) > 0.0

    # Huge jump (> 0.35 normalized distance) for car #11 should NOT bridge across y=0.20
    ht.update([_make_car(11, 0.10, 0.20)], 1000, 1000, now_ts=105.0)
    ht.update([_make_car(11, 0.85, 0.20)], 1000, 1000, now_ts=105.2)
    jump_y = round(0.20 * (ht.grid_h - 1))
    jump_mid_x = round(0.47 * (ht.grid_w - 1))
    assert float(ht.grid[jump_y, jump_mid_x]) == 0.0

    before_empty = float(ht.grid.sum())
    for step in range(500):
        ht.update([], 1000, 1000, now_ts=110.0 + step * 0.1)
    assert float(ht.grid.sum()) == pytest.approx(before_empty, rel=1e-5)

    # 2. Stationary parked-car heat cap across flickering track IDs + log1p visibility of single-pass lane
    ht2 = HotspotTracker(grid_w=160, grid_h=90, storage_path=tmp_path / "park.npy")
    for step in range(500):
        flicker_tid = (step % 10) + 1
        ht2.update([_make_car(flicker_tid, 0.85, 0.70)], 1000, 1000, now_ts=200.0 + step * 0.1)

    park_gx = round(0.85 * (ht2.grid_w - 1))
    park_gy = round(0.70 * (ht2.grid_h - 1))
    assert float(ht2.grid[park_gy, park_gx]) <= 3.5

    # Single moving pass along lane y=0.30, x: 0.20 -> 0.50
    for step, x in enumerate((0.20, 0.35, 0.50)):
        ht2.update([_make_car(50, x, 0.30)], 1000, 1000, now_ts=260.0 + step * 0.1)

    black = np.zeros((360, 640, 3), dtype=np.uint8)
    overlaid = ht2.render_overlay(black, alpha=0.55)
    lane_px_y = int(0.30 * 360)
    lane_px_x = int(0.35 * 640)
    assert int(overlaid[lane_px_y, lane_px_x].sum()) > 0

    # 3. Disk persistence round-trip
    ht2.save(force=True)
    meta_file = tmp_path / "park.meta.json"
    assert (tmp_path / "park.npy").exists()
    assert meta_file.exists()
    ht2_reloaded = HotspotTracker(grid_w=160, grid_h=90, storage_path=tmp_path / "park.npy")
    assert np.allclose(ht2_reloaded.grid, ht2.grid)
    assert ht2_reloaded.started_at == ht2.started_at

    # 4. API & StreamWorker reset synchronization + preserve_stationary on live reset
    settings = Settings(data_dir=str(tmp_path / "app_data"), webhook_url="https://example.com/hook")
    app = create_app(settings=settings, start_worker=False)
    with TestClient(app) as client:
        worker = app.state.worker
        worker.hotspot.update([_make_car(99, 0.80, 0.80)], 1000, 1000, now_ts=500.0)
        worker.db.increment_stats(unique_cars=1, total_cars=1)
        stats_res = client.get("/api/stats")
        assert stats_res.status_code == 200
        stats_json = stats_res.json()
        assert isinstance(stats_json.get("heatmap_started_at"), str)
        assert len(stats_json["heatmap_started_at"]) >= 10

        # Clear Heatmap clears only heatmap while keeping stats and stationary track memory
        clear_res = client.post("/api/heatmap/reset")
        assert clear_res.status_code == 200
        assert "heatmap_started_at" in clear_res.json()
        assert float(worker.hotspot.grid.max()) == 0.0
        assert client.get("/api/stats").json()["unique_cars"] == 1

        # Stationary frame of #99 at (0.80, 0.80) right after reset adds 0 heat
        worker.hotspot.update([_make_car(99, 0.80, 0.80)], 1000, 1000, now_ts=501.0)
        assert float(worker.hotspot.grid.max()) == 0.0

        # Once #99 leaves the spot, departure trail is immediately drawn
        worker.hotspot.update([_make_car(99, 0.70, 0.80)], 1000, 1000, now_ts=501.5)
        assert float(worker.hotspot.grid.max()) > 0.0

        # Reset Counts resets BOTH counters and cumulative heatmap (persisted on disk)
        worker.db.increment_stats(unique_cars=2, total_cars=3)
        reset_res = client.post("/api/stats/reset")
        assert reset_res.status_code == 200
        assert "heatmap_started_at" in reset_res.json()
        assert client.get("/api/stats").json()["unique_cars"] == 0
        assert float(worker.hotspot.grid.max()) == 0.0
        reloaded_after_reset = HotspotTracker(storage_path=settings.data_path / "heatmap.npy")
        assert float(reloaded_after_reset.grid.max()) == 0.0

        # Daily Summary Report with reset_after=True also clears cumulative heatmap
        worker.hotspot.update([_make_car(120, 0.30, 0.40)], 1000, 1000, now_ts=600.0)
        worker.db.increment_stats(unique_cars=4, total_cars=5)
        assert float(worker.hotspot.grid.max()) > 0.0
        import requests

        monkeypatch.setattr(
            requests, "post", lambda *args, **kwargs: SimpleNamespace(status_code=200, text="ok")
        )
        rep = worker.send_daily_report("https://example.com/hook", reset_after=True)
        assert rep["ok"] is True
        assert client.get("/api/stats").json()["unique_cars"] == 0
        assert float(worker.hotspot.grid.max()) == 0.0


def test_red_zone_webhook_sent_after_final_timestamped_snapshot(
    tmp_path: Path, monkeypatch
) -> None:
    import threading
    from types import SimpleNamespace

    import cv2
    import requests

    from app.database import Database
    from app.stream import StreamWorker

    posts: list[tuple[str, dict]] = []
    post_event = threading.Event()

    def _fake_post(url: str, **kwargs):
        data = dict(kwargs.get("data") or {})
        files_in = kwargs.get("files") or {}
        files_copy = {}
        for k, v in files_in.items():
            fname, payload_bytes, ctype = v
            raw = payload_bytes.read() if hasattr(payload_bytes, "read") else bytes(payload_bytes)
            files_copy[k] = (fname, raw, ctype)
        posts.append((url, {"data": data, "files": files_copy, "json": kwargs.get("json")}))
        post_event.set()
        return SimpleNamespace(status_code=204, text="")

    monkeypatch.setattr(requests, "post", _fake_post)

    settings = Settings(
        data_dir=str(tmp_path / "data"),
        webhook_url="https://discord.com/api/webhooks/123/abc",
        dwell_seconds=15.0,
        min_track_frames=1,
        alpr_enabled=False,
        ha_enabled=False,
    )
    db = Database(settings.db_path)
    worker = StreamWorker(settings=settings, db=db)
    zone = ZoneModel(
        id="z1",
        name="Fire Lane",
        points=[[0.3, 0.3], [0.7, 0.3], [0.7, 0.7], [0.3, 0.7]],
        enabled=True,
    )
    db.replace_zones([zone])

    w, h = 640, 360
    frame_trigger = np.full((h, w, 3), (20, 30, 40), dtype=np.uint8)
    frame_last_in_zone = np.full((h, w, 3), (180, 190, 200), dtype=np.uint8)
    frame_after_exit = np.full((h, w, 3), (0, 250, 0), dtype=np.uint8)

    # Step A: car #1 enters at t=1000.0 and crosses dwell threshold at t=1015.0 -> immediate DB record, NO webhook yet
    worker.monitor.process_tracks(
        [_make_car(1, 0.5, 0.5, w=w, h=h)],
        w,
        h,
        [zone],
        now_ts=1000.0,
        dwell_seconds=15.0,
        movement_threshold=0.015,
        min_track_frames=1,
    )
    step_trigger = worker.monitor.process_tracks(
        [_make_car(1, 0.5, 0.5, w=w, h=h)],
        w,
        h,
        [zone],
        now_ts=1015.0,
        dwell_seconds=15.0,
        movement_threshold=0.015,
        min_track_frames=1,
    )
    assert len(step_trigger.new_violations) == 1
    initial_flagged_at = step_trigger.new_violations[0].flagged_at
    worker._handle_step_events(
        frame=frame_trigger,
        w=w,
        h=h,
        tracks=[_make_car(1, 0.5, 0.5, w=w, h=h)],
        step=step_trigger,
        zones=[zone],
        counting_lines=[],
        cfg=worker.config,
        speeding_events=[],
        now_ts=1015.0,
        inferred_this_step=True,
    )
    viols_a = db.get_violations(limit=10)
    assert len(viols_a) == 1
    assert viols_a[0].dwell_seconds == 15.0
    snap_path = worker.snapshots_dir / viols_a[0].snapshot_filename
    assert snap_path.exists()
    initial_bytes = snap_path.read_bytes()
    assert len(posts) == 0

    # Step B: car #1 remains parked at t=1150.0 (150s = 2m 30s) on a changed frame -> preserves original trigger photo, still NO high-res refetch & NO webhook yet
    highres_calls_during_dwell: list[int] = []
    orig_highres = worker._get_highres_violation_frame

    def _spy_highres(fallback_frame: np.ndarray, cfg):
        highres_calls_during_dwell.append(1)
        return orig_highres(fallback_frame, cfg)

    monkeypatch.setattr(worker, "_get_highres_violation_frame", _spy_highres)

    step_mid = worker.monitor.process_tracks(
        [_make_car(1, 0.52, 0.52, w=w, h=h)],
        w,
        h,
        [zone],
        now_ts=1150.0,
        dwell_seconds=15.0,
        movement_threshold=0.025,
        min_track_frames=1,
    )
    worker._handle_step_events(
        frame=frame_last_in_zone,
        w=w,
        h=h,
        tracks=[_make_car(1, 0.52, 0.52, w=w, h=h)],
        step=step_mid,
        zones=[zone],
        counting_lines=[],
        cfg=worker.config,
        speeding_events=[],
        now_ts=1150.0,
        inferred_this_step=True,
    )
    assert len(posts) == 0
    assert highres_calls_during_dwell == []

    # Step C: car #1 moves outside zone on post-exit frames -> finalizes original trigger photo with 2m 30s dwell & final timestamp, then sends Discord webhook
    step_exit1 = worker.monitor.process_tracks(
        [_make_car(1, 0.1, 0.1, w=w, h=h)],
        w,
        h,
        [zone],
        now_ts=1151.0,
        dwell_seconds=15.0,
        movement_threshold=0.015,
        min_track_frames=1,
        dwell_grace_seconds=5.0,
    )
    worker._handle_step_events(
        frame=frame_after_exit,
        w=w,
        h=h,
        tracks=[_make_car(1, 0.1, 0.1, w=w, h=h)],
        step=step_exit1,
        zones=[zone],
        counting_lines=[],
        cfg=worker.config,
        speeding_events=[],
        now_ts=1151.0,
        inferred_this_step=True,
    )
    step_exit2 = worker.monitor.process_tracks(
        [_make_car(1, 0.1, 0.1, w=w, h=h)],
        w,
        h,
        [zone],
        now_ts=1154.0,
        dwell_seconds=15.0,
        movement_threshold=0.015,
        min_track_frames=1,
        dwell_grace_seconds=5.0,
    )
    worker._handle_step_events(
        frame=frame_after_exit,
        w=w,
        h=h,
        tracks=[_make_car(1, 0.1, 0.1, w=w, h=h)],
        step=step_exit2,
        zones=[zone],
        counting_lines=[],
        cfg=worker.config,
        speeding_events=[],
        now_ts=1154.0,
        inferred_this_step=True,
    )

    import json as _json

    def _discord_content(post_kw: dict) -> str:
        data_d = post_kw.get("data") or {}
        if data_d.get("content"):
            return str(data_d["content"])
        if data_d.get("payload_json"):
            return str(_json.loads(data_d["payload_json"]).get("content") or "")
        json_d = post_kw.get("json") or {}
        return str(json_d.get("content") or "")

    assert post_event.wait(timeout=2.0)
    assert len(posts) == 1
    assert highres_calls_during_dwell == []
    post_url, post_kw = posts[0]
    assert post_url.startswith("https://discord.com/api/webhooks/123/abc")
    assert "dwell: 2m 30s" in _discord_content(post_kw)
    uploaded_bytes = post_kw["files"]["file"][1]
    assert uploaded_bytes == snap_path.read_bytes()
    assert uploaded_bytes != initial_bytes

    decoded = cv2.imdecode(np.frombuffer(uploaded_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None
    corner_px = [int(c) for c in decoded[10, 10]]
    assert all(abs(px - exp) <= 10 for px, exp in zip(corner_px, (20, 30, 40)))

    viols_final = db.get_violations(limit=10)
    assert viols_final[0].dwell_seconds == 150.0
    assert viols_final[0].flagged_at != initial_flagged_at

    # Step D: active parked violation flushes cleanly once on stop(), without double-sending on subsequent reset
    post_event.clear()
    worker.monitor.process_tracks(
        [_make_car(2, 0.5, 0.5, w=w, h=h)],
        w,
        h,
        [zone],
        now_ts=2000.0,
        dwell_seconds=15.0,
        movement_threshold=0.015,
        min_track_frames=1,
    )
    step_car2 = worker.monitor.process_tracks(
        [_make_car(2, 0.5, 0.5, w=w, h=h)],
        w,
        h,
        [zone],
        now_ts=2020.0,
        dwell_seconds=15.0,
        movement_threshold=0.015,
        min_track_frames=1,
    )
    worker._handle_step_events(
        frame=frame_last_in_zone,
        w=w,
        h=h,
        tracks=[_make_car(2, 0.5, 0.5, w=w, h=h)],
        step=step_car2,
        zones=[zone],
        counting_lines=[],
        cfg=worker.config,
        speeding_events=[],
        now_ts=2020.0,
        inferred_this_step=True,
    )
    assert len(posts) == 1
    worker.stop()
    assert len(posts) == 2
    assert "CAR #2" in _discord_content(posts[1][1])
    worker.reset_all_counts()
    assert len(posts) == 2


def test_separate_vehicle_and_person_heatmaps_colors_and_mode_cycle(tmp_path: Path) -> None:
    def _make_person(
        track_id: int, cx: float = 0.5, y2: float = 0.5, w: int = 1000, h: int = 1000
    ) -> TrackedDetection:
        bw = 0.04 * w
        bh = 0.12 * h
        x1 = cx * w - bw * 0.5
        x2 = cx * w + bw * 0.5
        y1 = y2 * h - bh
        return TrackedDetection(
            track_id=track_id,
            class_id=PERSON_CLASS_ID,
            class_name="person",
            confidence=0.9,
            bbox_xyxy=(x1, y1, x2, y2 * h),
        )

    ht = HotspotTracker(grid_w=160, grid_h=90, storage_path=tmp_path / "dual.npy")

    # Heavy vehicle traffic along y=0.25 (25 passes) vs single pedestrian walk along y=0.75 (1 pass)
    t = 100.0
    for pass_idx in range(25):
        tid = 100 + pass_idx
        for x in (0.15, 0.35, 0.55):
            ht.update([_make_car(tid, x, 0.25)], 1000, 1000, now_ts=t)
            t += 0.2
    for x in (0.15, 0.35, 0.55):
        ht.update([_make_person(500, x, 0.75)], 1000, 1000, now_ts=t)
        t += 0.2

    black = np.zeros((360, 640, 3), dtype=np.uint8)
    px_x = int(0.35 * 640)
    veh_y = int(0.25 * 360)
    per_y = int(0.75 * 360)

    # 1. Mode "all": vehicles render warm (R >> B), people render cool (B >> R) despite 25x traffic ratio
    all_img = ht.render_overlay(black, alpha=0.65, mode="all")
    vb, _vg, vr = [int(v) for v in all_img[veh_y, px_x]]
    pb, _pg, pr = [int(v) for v in all_img[per_y, px_x]]
    assert vr > vb + 60
    assert pb > pr + 60

    # 2. Mode "vehicles": only vehicle lane rendered
    veh_only = ht.render_overlay(black, alpha=0.65, mode="vehicles")
    v_b, _v_g, v_r = [int(v) for v in veh_only[veh_y, px_x]]
    assert v_r > v_b + 60
    assert veh_only[per_y, px_x].tolist() == [0, 0, 0]

    # 3. Mode "people": only pedestrian path rendered
    per_only = ht.render_overlay(black, alpha=0.65, mode="people")
    p_b, _p_g, p_r = [int(v) for v in per_only[per_y, px_x]]
    assert p_b > p_r + 60
    assert per_only[veh_y, px_x].tolist() == [0, 0, 0]

    # 4. Class-independent stationary spot caps (parked car at (0.80, 0.50) does not suppress person)
    for step in range(40):
        ht.update([_make_car(700, 0.80, 0.50)], 1000, 1000, now_ts=t + step * 0.1)
    p_before = float(ht.person_grid.sum())
    ht.update([_make_person(701, 0.80, 0.50)], 1000, 1000, now_ts=t + 5.0)
    assert float(ht.person_grid.sum()) > p_before

    # 5. 2-channel .npy persistence round-trip & legacy 2D .npy upgrade
    ht.save(force=True)
    raw_saved = np.load(tmp_path / "dual.npy", allow_pickle=False)
    assert raw_saved.shape == (2, 90, 160)
    ht_reloaded = HotspotTracker(grid_w=160, grid_h=90, storage_path=tmp_path / "dual.npy")
    assert np.allclose(ht_reloaded.vehicle_grid, ht.vehicle_grid)
    assert np.allclose(ht_reloaded.person_grid, ht.person_grid)

    legacy_path = tmp_path / "legacy.npy"
    legacy_2d = np.zeros((90, 160), dtype=np.float32)
    legacy_2d[45, 80] = 4.2
    with legacy_path.open("wb") as fh:
        np.save(fh, legacy_2d)
    ht_legacy = HotspotTracker(grid_w=160, grid_h=90, storage_path=legacy_path)
    import pytest

    assert float(ht_legacy.vehicle_grid[45, 80]) == pytest.approx(4.2, rel=1e-5)
    assert float(ht_legacy.person_grid.max()) == 0.0

    # 6. Top-bar POST /api/heatmap/toggle cycles OFF -> All -> Cars -> People -> OFF
    settings = Settings(data_dir=str(tmp_path / "api_data"))
    app = create_app(settings=settings, start_worker=False)
    with TestClient(app) as client:
        assert client.get("/api/stats").json()["heatmap_enabled"] is False
        assert client.get("/api/stats").json()["heatmap_mode"] == "all"

        r1 = client.post("/api/heatmap/toggle").json()
        assert r1 == {"heatmap_enabled": True, "heatmap_mode": "all"}
        r2 = client.post("/api/heatmap/toggle").json()
        assert r2 == {"heatmap_enabled": True, "heatmap_mode": "vehicles"}
        r3 = client.post("/api/heatmap/toggle").json()
        assert r3 == {"heatmap_enabled": True, "heatmap_mode": "people"}
        r4 = client.post("/api/heatmap/toggle").json()
        assert r4 == {"heatmap_enabled": False, "heatmap_mode": "all"}

        r5 = client.post("/api/heatmap/toggle?mode=people").json()
        assert r5 == {"heatmap_enabled": True, "heatmap_mode": "people"}
        assert client.get("/api/stats").json()["heatmap_mode"] == "people"


def test_snapshots_only_draw_offending_subject_box_without_zones_lines_heatmap_or_bystanders(
    tmp_path: Path,
) -> None:
    import cv2

    from app.database import Database
    from app.detector import MonitorStepResult, ViolationDwellUpdate, ViolationEvent
    from app.stream import StreamWorker

    settings = Settings(
        data_dir=str(tmp_path / "data"),
        alpr_enabled=False,
        ha_enabled=False,
        webhook_url="",
        preview_max_width=960,
    )
    db = Database(settings.db_path)
    worker = StreamWorker(settings=settings, db=db)
    worker.toggle_heatmap(True, mode="all")

    red_zone = ZoneModel(
        id="z1",
        name="Fire Lane",
        points=[[0.05, 0.40], [0.55, 0.40], [0.55, 0.90], [0.05, 0.90]],
        enabled=True,
        color="#ef4444",
        zone_type="red_zone",
    )
    mask_zone = ZoneModel(
        id="m1",
        name="Background Street",
        points=[[0.05, 0.05], [0.95, 0.05], [0.95, 0.22], [0.05, 0.22]],
        enabled=True,
        color="#94a3b8",
        zone_type="exclusion",
    )
    count_line = CountingLineModel(
        id="l1",
        name="Main Flow",
        p1=[0.10, 0.65],
        p2=[0.90, 0.65],
        enabled=True,
        color="#38bdf8",
        line_role="both",
    )
    speed_line = CountingLineModel(
        id="l2",
        name="Radar Trap",
        p1=[0.10, 0.80],
        p2=[0.90, 0.80],
        enabled=True,
        color="#38bdf8",
        line_role="speed",
    )
    zones = [red_zone, mask_zone]
    lines = [count_line, speed_line]
    db.replace_zones(zones)
    db.replace_counting_lines(lines)

    w, h = 640, 360
    worker.hotspot.update([_make_car(99, 0.45, 0.30, w=w, h=h)], w, h, now_ts=100.0)
    worker.hotspot.update([_make_car(99, 0.55, 0.30, w=w, h=h)], w, h, now_ts=100.2)

    car1 = _make_car(1, 0.25, 0.60, w=w, h=h)
    car2 = _make_car(2, 0.80, 0.60, w=w, h=h)
    person3 = TrackedDetection(
        track_id=3,
        class_id=PERSON_CLASS_ID,
        class_name="person",
        confidence=0.9,
        bbox_xyxy=(0.63 * w, 0.23 * h, 0.67 * w, 0.35 * h),
    )
    tracks = [car1, car2, person3]
    statuses = {
        1: {
            "in_red_zone": True,
            "dwell_seconds": 16.0,
            "violation": True,
            "zone_name": "Fire Lane",
            "emergency": False,
        },
        2: {
            "in_red_zone": False,
            "dwell_seconds": 0.0,
            "violation": False,
            "zone_name": None,
            "emergency": False,
            "speed_mph": 34.0,
        },
        3: {
            "in_red_zone": False,
            "dwell_seconds": 0.0,
            "violation": False,
            "zone_name": None,
            "emergency": False,
        },
    }

    step = MonitorStepResult(
        new_violations=[
            ViolationEvent(
                track_id=1,
                zone_id="z1",
                zone_name="Fire Lane",
                vehicle_class="car",
                started_at="2026-11-18T18:00:00+00:00",
                flagged_at="2026-11-18T18:00:16+00:00",
                dwell_seconds=16.0,
            )
        ],
        track_statuses=statuses,
    )
    base_frame = np.full((h, w, 3), (80, 80, 80), dtype=np.uint8)
    worker._handle_step_events(
        frame=base_frame,
        w=w,
        h=h,
        tracks=tracks,
        step=step,
        zones=zones,
        counting_lines=lines,
        cfg=worker.config,
        speeding_events=[{"track_id": 2, "vehicle_class": "car", "speed_mph": 34.0}],
        now_ts=1016.0,
        inferred_this_step=True,
    )

    # Trigger live in-zone dwell refresh as well to confirm refreshed snapshots remain offender-only
    with worker._lock:
        worker._active_violation_snaps[(1, "z1")]["last_update_ts"] -= 10.0
    step_refresh = MonitorStepResult(
        dwell_updates=[
            ViolationDwellUpdate(
                violation_key=(1, "z1"),
                track_id=1,
                zone_id="z1",
                dwell_seconds=25.0,
                completed=False,
            )
        ],
        track_statuses={
            **statuses,
            1: {**statuses[1], "dwell_seconds": 25.0},
        },
    )
    worker._handle_step_events(
        frame=base_frame,
        w=w,
        h=h,
        tracks=tracks,
        step=step_refresh,
        zones=zones,
        counting_lines=lines,
        cfg=worker.config,
        speeding_events=[],
        now_ts=1025.0,
        inferred_this_step=True,
    )

    viols = db.get_violations(limit=10)
    viol_rec = next(v for v in viols if v.track_id == 1)
    speed_rec = next(v for v in viols if v.track_id == 2)

    def _is_bg(img: np.ndarray, px_x: int, px_y: int) -> bool:
        b, g, r = [int(c) for c in img[px_y, px_x]]
        return max(abs(b - 80), abs(g - 80), abs(r - 80)) <= 5

    # 1. Red-Zone violation snapshot: only car #1's box; no zones, lines, heatmap, anchor dot, or bystanders
    viol_img = cv2.imread(str(worker.snapshots_dir / viol_rec.snapshot_filename))
    assert viol_img is not None
    vb, _vg, vr = [int(c) for c in viol_img[int(0.55 * h), int(0.20 * w)]]
    assert vr >= 150 and vr > vb + 60  # Red bounding box on offending car #1 (1px JPEG chroma)
    assert _is_bg(viol_img, int(0.45 * w), int(0.85 * h))  # No red zone fill
    assert _is_bg(viol_img, int(0.50 * w), int(0.12 * h))  # No exclusion mask
    assert _is_bg(viol_img, int(0.60 * w), int(0.65 * h))  # No traffic line
    assert _is_bg(viol_img, int(0.60 * w), int(0.80 * h))  # No speed line
    assert _is_bg(viol_img, int(0.10 * w), int(0.80 * h))  # No speed line endpoint
    assert _is_bg(viol_img, int(0.50 * w), int(0.30 * h))  # No heatmap
    assert _is_bg(viol_img, int(0.75 * w), int(0.55 * h))  # No bystander car #2
    assert _is_bg(viol_img, int(0.63 * w), int(0.29 * h))  # No bystander person #3

    # 2. Speeding snapshot: only car #2's box; no car #1, zones, lines, heatmap, or bystander person
    speed_img = cv2.imread(str(worker.snapshots_dir / speed_rec.snapshot_filename))
    assert speed_img is not None
    assert not _is_bg(speed_img, int(0.75 * w), int(0.55 * h))  # Offending speeding car #2 box drawn
    assert _is_bg(speed_img, int(0.20 * w), int(0.55 * h))  # No car #1
    assert _is_bg(speed_img, int(0.45 * w), int(0.85 * h))  # No red zone fill
    assert _is_bg(speed_img, int(0.60 * w), int(0.65 * h))  # No traffic line
    assert _is_bg(speed_img, int(0.50 * w), int(0.30 * h))  # No heatmap
    assert _is_bg(speed_img, int(0.63 * w), int(0.29 * h))  # No bystander person #3

    # 3. Live Camera Feed preview still renders full zones, lines, heatmap, and all objects
    live_jpg = worker._render_preview_jpeg(base_frame, tracks, statuses, zones, lines, worker.config)
    assert live_jpg is not None
    live_img = cv2.imdecode(np.frombuffer(live_jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert live_img is not None
    lh, lw = live_img.shape[:2]
    assert not _is_bg(live_img, int(0.20 * lw), int(0.55 * lh))  # Car #1 box present
    assert not _is_bg(live_img, int(0.75 * lw), int(0.55 * lh))  # Car #2 box present
    assert not _is_bg(live_img, int(0.45 * lw), int(0.85 * lh))  # Red zone tint present
    assert not _is_bg(live_img, int(0.60 * lw), int(0.65 * lh))  # Traffic line present
    assert not _is_bg(live_img, int(0.50 * lw), int(0.30 * lh))  # Heatmap present


def test_heatmap_high_vs_low_traffic_visual_contrast() -> None:
    from app.detector import _PERSON_HEATMAP_LUT, _VEHICLE_HEATMAP_LUT

    def _make_person(
        track_id: int, cx: float = 0.5, y2: float = 0.5, w: int = 1000, h: int = 1000
    ) -> TrackedDetection:
        bw = 0.04 * w
        bh = 0.12 * h
        return TrackedDetection(
            track_id=track_id,
            class_id=PERSON_CLASS_ID,
            class_name="person",
            confidence=0.9,
            bbox_xyxy=(cx * w - bw * 0.5, y2 * h - bh, cx * w + bw * 0.5, y2 * h),
        )

    def _max_delta(img: np.ndarray, py: int, px: int, bg: int = 130) -> int:
        return int(np.abs(img[py, px].astype(int) - bg).max())

    # 1. Vehicle traffic: 1 (rare), 5 (light), 20 (medium), 50 (heavy) passes on daylight canvas
    ht = HotspotTracker(grid_w=320, grid_h=180)
    t = 100.0
    lanes = [("rare", 1, 0.12), ("light", 5, 0.30), ("med", 20, 0.55), ("heavy", 50, 0.80)]
    for idx, (_lbl, count, y) in enumerate(lanes):
        for pass_idx in range(count):
            tid = 1000 * idx + pass_idx + 1
            for x in (0.15, 0.50, 0.85):
                ht.update([_make_car(tid, x, y)], 1000, 1000, now_ts=t)
                t += 0.1

    day = np.full((360, 640, 3), (130, 130, 130), dtype=np.uint8)
    out = ht.render_overlay(day, mode="vehicles")
    deltas: dict[str, int] = {}
    for lbl, _count, y in lanes:
        deltas[lbl] = _max_delta(out, int(y * 360), int(0.50 * 640))

    heavy_b, heavy_g, heavy_r = [int(c) for c in out[int(0.80 * 360), int(0.50 * 640)]]
    assert deltas["rare"] < deltas["light"] < deltas["med"] < deltas["heavy"]
    assert deltas["rare"] <= 4
    assert deltas["light"] <= 15
    assert deltas["heavy"] >= 80
    assert deltas["heavy"] >= 5 * max(deltas["light"], 1)
    assert heavy_g >= 200 and heavy_r >= 210 and heavy_r > heavy_b + 80

    # 2. Compact 50-pass hotspot surrounded by sprawling 1-pass trails keeps hotspot dominant
    ht_sprawl = HotspotTracker(grid_w=320, grid_h=180)
    t2 = 100.0
    for row_i in range(15):
        y = 0.08 + row_i * 0.06
        for x in (0.05, 0.35, 0.65, 0.95):
            ht_sprawl.update([_make_car(10 + row_i, x, y)], 1000, 1000, now_ts=t2)
            t2 += 0.1
    for pass_idx in range(50):
        for x in (0.45, 0.55):
            ht_sprawl.update([_make_car(500 + pass_idx, x, 0.50)], 1000, 1000, now_ts=t2)
            t2 += 0.1

    encoded = ht_sprawl._encode_layer(ht_sprawl.vehicle_grid, _VEHICLE_HEATMAP_LUT)
    assert encoded is not None
    _c_sprawl, w_sprawl = encoded
    assert int(w_sprawl[round(0.50 * 179), round(0.50 * 319)]) >= 240
    assert int(w_sprawl[round(0.08 * 179), round(0.50 * 319)]) <= 12

    # 3. Pedestrian layer ("people"): 50-pass walkway pops in cyan vs faint 5-pass & 1-pass paths
    ht_ped = HotspotTracker(grid_w=320, grid_h=180)
    t3 = 200.0
    p_lanes = [("rare", 1, 0.80), ("light", 5, 0.55), ("heavy", 50, 0.30)]
    for idx, (_lbl, count, y) in enumerate(p_lanes):
        for pass_idx in range(count):
            tid = 2000 * idx + pass_idx + 1
            for x in (0.15, 0.50, 0.85):
                ht_ped.update([_make_person(tid, x, y)], 1000, 1000, now_ts=t3)
                t3 += 0.1

    out_ped = ht_ped.render_overlay(day, mode="people")
    p_deltas = {lbl: _max_delta(out_ped, int(y * 360), int(0.50 * 640)) for lbl, _c, y in p_lanes}
    hb, hg, hr = [int(c) for c in out_ped[int(0.30 * 360), int(0.50 * 640)]]
    assert p_deltas["rare"] < p_deltas["light"] < p_deltas["heavy"]
    assert p_deltas["rare"] <= 4
    assert p_deltas["light"] <= 15
    assert p_deltas["heavy"] >= 80
    assert hb >= 210 and hg >= 200 and hb > hr + 80


def test_reset_counts_and_daily_report_clear_violations_and_snapshots(
    tmp_path: Path, monkeypatch
) -> None:
    import threading
    from datetime import datetime
    from types import SimpleNamespace

    import requests

    from app.database import Database
    from app.detector import MonitorStepResult, ViolationEvent

    # Part A: POST /api/stats/reset flushes pending red-zone webhook first, then clears DB & snapshot files
    settings_a = Settings(
        data_dir=str(tmp_path / "data_a"),
        alpr_enabled=False,
        ha_enabled=False,
        webhook_url="https://discord.com/api/webhooks/123/abc",
        preview_max_width=640,
    )
    app_a = create_app(settings=settings_a, start_worker=False)
    posts_a: list[tuple[str, dict]] = []
    redzone_sent = threading.Event()
    immediate_sent = threading.Event()

    import json as _json_a

    def _discord_content_a(kw: dict) -> str:
        data_d = kw.get("data") or {}
        if data_d.get("content"):
            return str(data_d["content"])
        if data_d.get("payload_json"):
            return str(_json_a.loads(data_d["payload_json"]).get("content") or "")
        return str((kw.get("json") or {}).get("content") or "")

    def _fake_post_a(url: str, **kwargs):
        posts_a.append((url, kwargs))
        content = _discord_content_a(kwargs)
        if "Red-Zone Violation" in content:
            redzone_sent.set()
        if sum(1 for _, kw in posts_a if "Red-Zone Violation" not in _discord_content_a(kw)) >= 2:
            immediate_sent.set()
        return SimpleNamespace(status_code=204, text="")

    monkeypatch.setattr(requests, "post", _fake_post_a)

    with TestClient(app_a) as client_a:
        worker_a = app_a.state.worker
        w, h = 640, 360
        frame = np.full((h, w, 3), (90, 95, 100), dtype=np.uint8)
        car1 = _make_car(1, 0.25, 0.60, w=w, h=h)
        person2 = TrackedDetection(
            track_id=2,
            class_id=PERSON_CLASS_ID,
            class_name="person",
            confidence=0.9,
            bbox_xyxy=(0.45 * w, 0.30 * h, 0.50 * w, 0.45 * h),
        )
        car3 = _make_car(3, 0.75, 0.60, w=w, h=h)
        now_iso = datetime.now().astimezone().isoformat()
        step_a = MonitorStepResult(
            new_violations=[
                ViolationEvent(
                    track_id=1,
                    zone_id="z1",
                    zone_name="Fire Lane",
                    vehicle_class="car",
                    started_at=now_iso,
                    flagged_at=now_iso,
                    dwell_seconds=16.0,
                ),
                ViolationEvent(
                    track_id=2,
                    zone_id="person_zone_pz1",
                    zone_name="Front Porch",
                    vehicle_class="person",
                    started_at=now_iso,
                    flagged_at=now_iso,
                    dwell_seconds=10.0,
                ),
            ],
            track_statuses={
                1: {"in_red_zone": True, "dwell_seconds": 16.0, "violation": True, "zone_name": "Fire Lane", "emergency": False},
                2: {"in_person_zone": True, "person_dwell_seconds": 10.0, "person_violation": True, "emergency": False},
                3: {"in_red_zone": False, "dwell_seconds": 0.0, "violation": False, "emergency": False, "speed_mph": 36.0},
            },
        )
        worker_a._handle_step_events(
            frame=frame,
            w=w,
            h=h,
            tracks=[car1, person2, car3],
            step=step_a,
            zones=[],
            counting_lines=[],
            cfg=worker_a.config,
            speeding_events=[{"track_id": 3, "vehicle_class": "car", "speed_mph": 36.0}],
            now_ts=1000.0,
            inferred_this_step=True,
        )
        assert immediate_sent.wait(timeout=2.0)

        before_viols = client_a.get("/api/violations").json()
        assert len(before_viols) == 3
        snap_names = [v["snapshot_filename"] for v in before_viols]
        assert all((worker_a.snapshots_dir / name).exists() for name in snap_names)
        assert client_a.get("/api/stats").json()["violations_total"] == 3
        assert worker_a.build_ha_payload()["violations_total"] == 3

        reset_res = client_a.post("/api/stats/reset")
        assert reset_res.status_code == 200
        assert redzone_sent.wait(timeout=2.0)

        redzone_posts = [
            kw for _u, kw in posts_a if "Red-Zone Violation" in _discord_content_a(kw)
        ]
        assert len(redzone_posts) == 1
        assert redzone_posts[0]["files"]["file"][1].startswith(b"\xff\xd8")

        assert client_a.get("/api/violations").json() == []
        stats_after = client_a.get("/api/stats").json()
        assert stats_after["violations_total"] == 0
        assert stats_after["last_violation"] is None
        ha_after = worker_a.build_ha_payload()
        assert ha_after["violations_total"] == 0
        assert ha_after["last_violation"] is None
        assert list(worker_a.snapshots_dir.glob("*.jpg")) == []

    # Part B: Daily Report preserves violations on failure or reset_after=False, and clears them on success
    settings_b = Settings(data_dir=str(tmp_path / "data_b"))
    app_b = create_app(settings=settings_b, start_worker=False)
    with TestClient(app_b) as client_b:
        db_b: Database = app_b.state.db
        worker_b = app_b.state.worker
        now_local_iso = datetime.now().astimezone().isoformat()
        rec1 = db_b.add_violation(
            track_id=10,
            zone_id="z1",
            zone_name="Fire Lane",
            vehicle_class="car",
            started_at=now_local_iso,
            flagged_at=now_local_iso,
            dwell_seconds=25.0,
            snapshot_filename="violation_rep1.jpg",
        )
        rec2 = db_b.add_violation(
            track_id=11,
            zone_id="person_zone_pz1",
            zone_name="Walkway",
            vehicle_class="person",
            started_at=now_local_iso,
            flagged_at=now_local_iso,
            dwell_seconds=8.0,
            snapshot_filename="person_rep2.jpg",
        )
        (worker_b.snapshots_dir / "violation_rep1.jpg").write_bytes(b"\xff\xd8\xff\xd9")
        (worker_b.snapshots_dir / "person_rep2.jpg").write_bytes(b"\xff\xd8\xff\xd9")
        with worker_b._lock:
            worker_b._last_violation = rec2.model_dump()
        db_b.increment_stats(unique_cars=3, total_cars=5, person_alerts=1)

        # Failed webhook (HTTP 500) must leave violations & snapshots untouched
        monkeypatch.setattr(requests, "post", lambda *a, **kw: SimpleNamespace(status_code=500, text="err"))
        fail_res = client_b.post(
            "/api/report/daily/send",
            json={"webhook_url": "https://discord.com/api/webhooks/test/tok"},
        )
        assert fail_res.status_code == 200
        assert fail_res.json()["ok"] is False
        assert len(client_b.get("/api/violations").json()) == 2
        assert (worker_b.snapshots_dir / "violation_rep1.jpg").exists()
        assert (worker_b.snapshots_dir / "person_rep2.jpg").exists()

        # reset_after=False leaves violations & snapshots untouched
        monkeypatch.setattr(requests, "post", lambda *a, **kw: SimpleNamespace(status_code=204, text=""))
        keep_res = worker_b.send_daily_report(
            "https://discord.com/api/webhooks/test/tok",
            reset_after=False,
        )
        assert keep_res["ok"] is True
        assert keep_res["reset"] is False
        assert len(client_b.get("/api/violations").json()) == 2
        assert (worker_b.snapshots_dir / "violation_rep1.jpg").exists()
        assert (worker_b.snapshots_dir / "person_rep2.jpg").exists()

        # Successful daily report (reset_after=True) reports counts in summary, then clears violations & snapshots
        ok_res = client_b.post(
            "/api/report/daily/send",
            json={"webhook_url": "https://discord.com/api/webhooks/test/tok"},
        )
        assert ok_res.status_code == 200
        body = ok_res.json()
        assert body["ok"] is True
        assert body["reset"] is True
        assert body["summary"]["violations_today"] == 2
        assert body["summary"]["person_alerts_today"] == 1
        assert isinstance(body.get("heatmap_started_at"), str) and len(body["heatmap_started_at"]) >= 10
        assert client_b.get("/api/violations").json() == []
        stats_b = client_b.get("/api/stats").json()
        assert stats_b["violations_total"] == 0
        assert stats_b["last_violation"] is None
        assert not (worker_b.snapshots_dir / rec1.snapshot_filename).exists()
        assert not (worker_b.snapshots_dir / rec2.snapshot_filename).exists()

    # Part C: UI handlers refresh the violations window after reset and daily report
    app_js = Path("static/app.js").read_text(encoding="utf-8")
    reset_block = app_js.split('document.getElementById("btnResetStats").addEventListener', 1)[1].split("\n});", 1)[0]
    report_block = app_js.split('document.getElementById("btnSendDailyReport").addEventListener', 1)[1].split("\n});", 1)[0]
    assert "refreshViolations()" in reset_block
    assert "refreshViolations()" in report_block


def test_daily_heatmap_rollover_and_settings_clear_confirmation(
    tmp_path: Path, monkeypatch
) -> None:
    import re
    from datetime import datetime, timedelta, timezone
    from types import SimpleNamespace

    import requests

    from app.database import Database
    from app.detector import HotspotTracker
    from app.stream import StreamWorker

    base_local = datetime.now().astimezone().replace(hour=10, minute=0, second=0, microsecond=0)
    day1_morning_utc = base_local.astimezone(timezone.utc)
    day1_afternoon = base_local.replace(hour=15, minute=0)
    day2_midnight = (base_local + timedelta(days=1)).replace(hour=0, minute=5)
    day2_morning = (base_local + timedelta(days=1)).replace(hour=9, minute=30)

    # 1. Daily rollover with daily_report_enabled=False (midnight resets cumulative heatmap cleanly)
    s1 = Settings(data_dir=str(tmp_path / "data_rollover"), daily_report_enabled=False)
    w1 = StreamWorker(settings=s1, db=Database(s1.db_path))
    w1.hotspot.reset(started_at=day1_morning_utc.isoformat())
    w1.hotspot.update([_make_car(1, 0.4, 0.5)], 1000, 1000, now_ts=100.0)
    w1.hotspot.update([_make_car(1, 0.6, 0.5)], 1000, 1000, now_ts=100.5)
    assert float(w1.hotspot.grid.max()) > 0.0

    # Same local calendar day -> heatmap preserved
    res_same = w1._check_daily_maintenance(now_local=day1_afternoon)
    assert res_same == {"report_sent": False, "heatmap_rollover": False}
    assert float(w1.hotspot.grid.max()) > 0.0

    # Cross local midnight -> heatmap resets & persists zeroed grid + new started_at
    res_roll = w1._check_daily_maintenance(now_local=day2_midnight)
    assert res_roll == {"report_sent": False, "heatmap_rollover": True}
    assert float(w1.hotspot.grid.max()) == 0.0
    assert w1._iso_to_local_date(w1.hotspot.started_at) == day2_midnight.strftime("%Y-%m-%d")
    reloaded = HotspotTracker(storage_path=s1.data_path / "heatmap.npy")
    assert float(reloaded.grid.max()) == 0.0

    # New day traffic accumulates and is not wiped on another same-day check
    w1.hotspot.update([_make_car(2, 0.5, 0.5)], 1000, 1000, now_ts=200.0)
    res_day2 = w1._check_daily_maintenance(now_local=day2_morning)
    assert res_day2 == {"report_sent": False, "heatmap_rollover": False}
    assert float(w1.hotspot.grid.max()) > 0.0

    # 2. Scheduled End-of-Day report (23:55) + anti-double-wipe guard across 00:05
    s2 = Settings(
        data_dir=str(tmp_path / "data_report_rollover"),
        daily_report_enabled=True,
        daily_report_time="23:55",
        webhook_url="https://discord.com/api/webhooks/123/abc",
    )
    w2 = StreamWorker(settings=s2, db=Database(s2.db_path))
    w2.hotspot.reset(started_at=day1_morning_utc.isoformat())
    w2.hotspot.update([_make_car(10, 0.4, 0.6)], 1000, 1000, now_ts=100.0)
    w2.db.increment_stats(unique_cars=2, total_cars=4)

    posts: list[dict] = []
    monkeypatch.setattr(
        requests,
        "post",
        lambda url, **kw: (posts.append(kw) or SimpleNamespace(status_code=204, text="")),
    )
    day1_eod = base_local.replace(hour=23, minute=56)
    res_eod = w2._check_daily_maintenance(now_local=day1_eod)
    assert res_eod == {"report_sent": True, "heatmap_rollover": False}
    assert len(posts) == 1
    assert float(w2.hotspot.grid.max()) == 0.0
    assert w2.db.get_meta("last_daily_report_date") == day1_eod.strftime("%Y-%m-%d")

    # Late-night traffic at 23:58 must NOT be wiped 9 minutes later at 00:05
    w2.hotspot.update([_make_car(11, 0.5, 0.6)], 1000, 1000, now_ts=110.0)
    res_after_mid = w2._check_daily_maintenance(now_local=day2_midnight)
    assert res_after_mid == {"report_sent": False, "heatmap_rollover": False}
    assert float(w2.hotspot.grid.max()) > 0.0

    # If day 2's daily report fails / is missed, crossing into day 3 forces rollover
    day3_midnight = (base_local + timedelta(days=2)).replace(hour=0, minute=5)
    res_day3 = w2._check_daily_maintenance(now_local=day3_midnight)
    assert res_day3 == {"report_sent": False, "heatmap_rollover": True}
    assert float(w2.hotspot.grid.max()) == 0.0
    assert w2._iso_to_local_date(w2.hotspot.started_at) == day3_midnight.strftime("%Y-%m-%d")

    # 3. UI check: Clear Heatmap moved out of top bar into Settings footer + accessible confirm dialog
    html = Path("static/index.html").read_text(encoding="utf-8")
    topbar_m = re.search(r'<header class="topbar">.*?</header>', html, re.DOTALL)
    settings_m = re.search(r'<dialog[^>]*id="settingsModal"[^>]*>.*?</dialog>', html, re.DOTALL)
    confirm_m = re.search(r'<dialog[^>]*id="confirmHeatmapClearModal"[^>]*>.*?</dialog>', html, re.DOTALL)
    assert topbar_m is not None and settings_m is not None and confirm_m is not None
    assert 'id="btnHeatmapReset"' not in topbar_m.group(0)
    assert 'id="btnHeatmapReset"' in settings_m.group(0)

    confirm_html = confirm_m.group(0)
    assert 'method="dialog"' in confirm_html
    assert 'aria-labelledby="confirmHeatmapClearTitle"' in confirm_html
    assert 'closedby="any"' in confirm_html
    assert 'value="confirm"' in confirm_html
    assert re.search(r'<button[^>]*value="cancel"[^>]*autofocus', confirm_html)

    app_js = Path("static/app.js").read_text(encoding="utf-8")
    assert "confirmHeatmapClearModal.returnValue" in app_js
    assert 'confirmHeatmapClearModal.returnValue = ""' in app_js


def test_discord_daily_forum_threads_and_midnight_report(
    tmp_path: Path, monkeypatch
) -> None:
    import json
    from datetime import datetime, timedelta
    from urllib.parse import parse_qs, urlsplit

    import requests

    from app.database import Database
    from app.detector import MonitorStepResult, ViolationEvent
    from app.stream import StreamWorker

    posts: list[tuple[str, dict]] = []
    mode = {"type": "forum", "next_tid": 9000, "fail_404_once": False}

    class _FakeResp:
        def __init__(self, status_code: int, body: dict | None = None, text: str = "") -> None:
            self.status_code = status_code
            self._body = body
            self.text = text

        def json(self) -> dict:
            if self._body is None:
                raise ValueError("no json body")
            return self._body

    def _fake_post(url: str, **kwargs):
        posts.append((url, kwargs))
        qs = parse_qs(urlsplit(url).query)
        has_tid = "thread_id" in qs
        has_thread_name = False
        if kwargs.get("json") and "thread_name" in kwargs["json"]:
            has_thread_name = True
        elif kwargs.get("data") and kwargs["data"].get("payload_json"):
            pj = json.loads(kwargs["data"]["payload_json"])
            has_thread_name = "thread_name" in pj

        if mode["fail_404_once"] and has_tid:
            mode["fail_404_once"] = False
            return _FakeResp(404, {"message": "Unknown Channel"}, '{"message": "Unknown Channel"}')

        if mode["type"] == "text" and has_thread_name:
            return _FakeResp(400, {"code": 220003}, '{"code": 220003}')

        if has_thread_name and qs.get("wait") == ["true"]:
            mode["next_tid"] += 1
            tid = str(mode["next_tid"])
            return _FakeResp(200, {"id": f"msg_{tid}", "channel_id": tid})

        return _FakeResp(204, None, "")

    monkeypatch.setattr(requests, "post", _fake_post)

    # Use explicit two local consecutive days (day1 -> day2 00:01 midnight -> day2 09:00)
    day1_local = datetime.now().astimezone().replace(hour=14, minute=10, second=0, microsecond=0)
    day2_midnight = (day1_local + timedelta(days=1)).replace(hour=0, minute=1, second=0, microsecond=0)
    day2_morning = (day1_local + timedelta(days=1)).replace(hour=9, minute=0, second=0, microsecond=0)
    day1_str = day1_local.strftime("%Y-%m-%d")
    day2_str = day2_midnight.strftime("%Y-%m-%d")

    settings = Settings(
        data_dir=str(tmp_path / "data"),
        alpr_enabled=False,
        ha_enabled=False,
        webhook_url="https://discord.com/api/webhooks/777/tok",
        discord_daily_threads=True,
        daily_report_enabled=True,
        daily_report_time="00:00",
        dwell_seconds=15.0,
        min_track_frames=1,
    )
    app = create_app(settings=settings, start_worker=False)
    with TestClient(app) as client:
        db: Database = app.state.db
        worker: StreamWorker = app.state.worker
        assert worker.config.daily_report_time == "00:00"
        assert worker.config.discord_daily_threads is True

        # 1. Afternoon on Day 1 must NOT prematurely fire midnight report
        w, h = 640, 360
        frame = np.full((h, w, 3), (60, 70, 80), dtype=np.uint8)
        early_chk = worker._check_daily_maintenance(now_local=day1_local)
        assert early_chk["report_sent"] is False

        # 2. First alert on Day 1 (speeding with JPEG) creates Forum thread via ?wait=true + payload_json.thread_name
        snap1 = worker.snapshots_dir / "speeding_d1_1.jpg"
        snap1.write_bytes(b"\xff\xd8\xff\xd9")
        worker._dispatch_webhook(
            worker.config.webhook_url,
            {
                "id": 1,
                "track_id": 10,
                "zone_id": "speeding",
                "zone_name": "Speeding 35.0 mph (limit 25 mph)",
                "vehicle_class": "car",
                "flagged_at": day1_local.isoformat(),
                "dwell_seconds": 35.0,
            },
            snap1,
            synchronous=True,
        )
        assert len(posts) == 1
        u0, kw0 = posts[0]
        assert "wait=true" in u0
        assert "thread_id=" not in u0
        pj0 = json.loads(kw0["data"]["payload_json"])
        assert pj0["thread_name"] == f"Car Tracker — {day1_str}"
        assert "Speeding Alert" in pj0["content"]
        assert kw0["files"]["file"][0] == "speeding_d1_1.jpg"
        saved_meta = json.loads(db.get_meta("discord_daily_thread") or "{}")
        assert saved_meta["date"] == day1_str
        assert saved_meta["thread_id"] == "9001"

        # 3. Second alert on Day 1 (even from a fresh restarted worker) appends to existing thread_id=9001
        worker_restarted = StreamWorker(settings=settings, db=db)
        snap2 = worker_restarted.snapshots_dir / "person_d1_2.jpg"
        snap2.write_bytes(b"\xff\xd8\xff\xd9")
        worker_restarted._dispatch_webhook(
            worker_restarted.config.webhook_url,
            {
                "id": 2,
                "track_id": 11,
                "zone_id": "person_zone_1",
                "zone_name": "Porch",
                "vehicle_class": "person",
                "flagged_at": day1_local.isoformat(),
                "dwell_seconds": 8.0,
            },
            snap2,
            synchronous=True,
        )
        assert len(posts) == 2
        u1, kw1 = posts[1]
        assert "thread_id=9001" in u1
        assert "payload_json" not in kw1
        assert "After-Hours Person Alert" in kw1["data"]["content"]

        # 4. Parked Red-Zone vehicle on Day 1 + midnight (00:01 on Day 2) flushes parked alert INTO Day 1 thread (9001),
        #    then posts Daily Report as the LAST message inside Day 1 thread (9001), and clears DB + heatmap
        zone = ZoneModel(
            id="z1",
            name="Fire Lane",
            points=[[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]],
            enabled=True,
        )
        db.replace_zones([zone])
        worker_restarted.hotspot.reset(started_at=day1_local.isoformat())
        worker_restarted.monitor.process_tracks(
            [_make_car(5, 0.5, 0.5, w=w, h=h)],
            w,
            h,
            [zone],
            now_ts=100.0,
            dwell_seconds=15.0,
            movement_threshold=0.015,
            min_track_frames=1,
        )
        step_v = worker_restarted.monitor.process_tracks(
            [_make_car(5, 0.5, 0.5, w=w, h=h)],
            w,
            h,
            [zone],
            now_ts=116.0,
            dwell_seconds=15.0,
            movement_threshold=0.015,
            min_track_frames=1,
        )
        step_v.new_violations[0].flagged_at = day1_local.isoformat()
        worker_restarted._handle_step_events(
            frame=frame,
            w=w,
            h=h,
            tracks=[_make_car(5, 0.5, 0.5, w=w, h=h)],
            step=step_v,
            zones=[zone],
            counting_lines=[],
            cfg=worker_restarted.config,
            speeding_events=[],
            now_ts=116.0,
            inferred_this_step=True,
        )
        db.increment_stats(unique_cars=2, total_cars=6, now=day1_local)
        assert len(posts) == 2

        mid_res = worker_restarted._check_daily_maintenance(now_local=day2_midnight)
        assert mid_res == {"report_sent": True, "heatmap_rollover": False}
        assert len(posts) == 4
        # Message 3 (index 2): flushed Red-Zone alert in Day 1's thread 9001
        u2, kw2 = posts[2]
        assert "thread_id=9001" in u2
        assert "Red-Zone Violation" in kw2["data"]["content"]
        # Message 4 (index 3): closing Daily Summary Report for Day 1 in Day 1's thread 9001
        u3, kw3 = posts[3]
        assert "thread_id=9001" in u3
        assert f"Daily Car Tracker Report — {day1_str}" in kw3["json"]["content"]
        assert db.get_meta("last_daily_report_date") == day1_str
        assert client.get("/api/violations").json() == []
        assert client.get("/api/stats").json()["total_cars"] == 0

        # 5. Next alert on Day 2 morning starts a brand-new thread (9002) titled with day2_str
        snap3 = worker_restarted.snapshots_dir / "speeding_d2_1.jpg"
        snap3.write_bytes(b"\xff\xd8\xff\xd9")
        worker_restarted._dispatch_webhook(
            worker_restarted.config.webhook_url,
            {
                "id": 3,
                "track_id": 20,
                "zone_id": "speeding",
                "zone_name": "Speeding 31.0 mph (limit 25 mph)",
                "vehicle_class": "car",
                "flagged_at": day2_morning.isoformat(),
                "dwell_seconds": 31.0,
            },
            snap3,
            synchronous=True,
        )
        assert len(posts) == 5
        u4, kw4 = posts[4]
        assert "wait=true" in u4
        pj4 = json.loads(kw4["data"]["payload_json"])
        assert pj4["thread_name"] == f"Car Tracker — {day2_str}"

        # 6. Deleted/archived cached thread (HTTP 404) automatically recovers by creating a replacement thread (9003)
        mode["fail_404_once"] = True
        worker_restarted._dispatch_webhook(
            worker_restarted.config.webhook_url,
            {
                "id": 4,
                "track_id": 21,
                "zone_id": "speeding",
                "zone_name": "Speeding 29.0 mph (limit 25 mph)",
                "vehicle_class": "car",
                "flagged_at": day2_morning.isoformat(),
                "dwell_seconds": 29.0,
            },
            snap3,
            synchronous=True,
        )
        assert len(posts) == 7
        assert "thread_id=9002" in posts[5][0]
        assert "wait=true" in posts[6][0]
        assert json.loads(db.get_meta("discord_daily_thread"))["thread_id"] == "9003"

        # 7. Standard Text Channel webhook (returns HTTP 400 on thread_name) gracefully falls back to plain message
        mode["type"] = "text"
        test_res = client.post(
            "/api/webhook/test",
            json={
                "webhook_url": "https://discord.com/api/webhooks/888/textchan",
                "discord_daily_threads": True,
            },
        )
        assert test_res.status_code == 200
        assert test_res.json()["ok"] is True
        assert posts[-1][0] == "https://discord.com/api/webhooks/888/textchan"
        assert "Test Alert" in posts[-1][1]["json"]["content"]
        assert "thread_name" not in posts[-1][1]["json"]


def test_stream_timeouts_and_stall_watchdog_recovery(tmp_path: Path, monkeypatch) -> None:
    import sys
    import threading
    import time

    import cv2

    import app.stream as stream_mod
    from app.config import RuntimeConfig, Settings
    from app.database import Database
    from app.stream import StreamWorker, _FFmpegVAAPICapture, _open_cv_capture

    # 1. _FFmpegVAAPICapture._build_cmd() sets protocol-appropriate FFmpeg I/O timeouts
    rtsp_cap = _FFmpegVAAPICapture("rtsp://user:pass@192.168.1.10:554/h264Preview_01_main", read_timeout=12.0)
    rtsp_cmd, _ = rtsp_cap._build_cmd()
    assert "-rtsp_transport" in rtsp_cmd
    assert rtsp_cmd[rtsp_cmd.index("-rtsp_transport") + 1] == "tcp"
    assert "-timeout" in rtsp_cmd
    assert rtsp_cmd[rtsp_cmd.index("-timeout") + 1] == "12000000"
    assert "-rw_timeout" not in rtsp_cmd

    rtmp_cap = _FFmpegVAAPICapture("rtmp://192.168.1.10:1935/bcs/channel0_main.bcs", read_timeout=9.0)
    rtmp_cmd, _ = rtmp_cap._build_cmd()
    assert "-rw_timeout" in rtmp_cmd
    assert rtmp_cmd[rtmp_cmd.index("-rw_timeout") + 1] == "9000000"
    assert "-timeout" not in rtmp_cmd  # Never pass -timeout to rtmp:// (implies -rtmp_listen 1)

    # 2. _FFmpegVAAPICapture read timeout on mid-stream stall & open() timeout before first frame
    stall_mid_script = (
        "import sys, time; "
        "sys.stderr.write('Stream #0:0: Video: h264, vaapi_vld, 32x24, 15 fps\\n'); "
        "sys.stderr.flush(); "
        "sys.stdout.buffer.write(bytes([42]) * (32 * 24 * 3)); "
        "sys.stdout.buffer.flush(); "
        "time.sleep(10)"
    )
    mid_cap = _FFmpegVAAPICapture(
        "rtsp://example/stall_mid",
        ffmpeg_cmd=[sys.executable, "-c", stall_mid_script],
        read_timeout=0.5,
    )
    assert mid_cap.open(timeout=3.0) is True
    assert mid_cap.grab() is True  # prefetched frame 1
    t_start = time.monotonic()
    assert mid_cap.grab() is False  # frame 2 stalls -> bounded read_timeout triggers
    assert (time.monotonic() - t_start) < 2.0
    mid_cap.release()
    assert mid_cap.isOpened() is False

    stall_open_script = (
        "import sys, time; "
        "sys.stderr.write('Stream #0:0: Video: h264, vaapi_vld, 32x24, 15 fps\\n'); "
        "sys.stderr.flush(); "
        "time.sleep(10)"
    )
    open_stall_cap = _FFmpegVAAPICapture(
        "rtsp://example/stall_open",
        ffmpeg_cmd=[sys.executable, "-c", stall_open_script],
        read_timeout=0.5,
    )
    t_open = time.monotonic()
    assert open_stall_cap.open(timeout=0.6) is False
    assert (time.monotonic() - t_open) < 2.5
    open_stall_cap.release()

    # 3. _open_cv_capture() passes OPEN/READ timeout props for network URLs and omits for local files
    vc_calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

    class _DummyVC:
        def isOpened(self) -> bool:
            return False

        def release(self) -> None:
            pass

    def _fake_vc(*args: object, **kwargs: object) -> _DummyVC:
        vc_calls.append((args, kwargs))
        return _DummyVC()

    monkeypatch.setattr(stream_mod.cv2, "VideoCapture", _fake_vc)
    _open_cv_capture("rtsp://192.168.1.10/stream", is_file=False, open_timeout_ms=11000, read_timeout_ms=12000)
    _open_cv_capture("/tmp/sample.mp4", is_file=True, open_timeout_ms=11000, read_timeout_ms=12000)
    assert len(vc_calls) == 2
    net_args = vc_calls[0][0]
    assert len(net_args) == 3
    assert net_args[2] == [
        cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
        11000,
        cv2.CAP_PROP_READ_TIMEOUT_MSEC,
        12000,
    ]
    file_args = vc_calls[1][0]
    assert len(file_args) == 2

    # 4. _consume_live_capture_loop sets alive=False, records error, and releases cap on exception
    db = Database(tmp_path / "resilience.db")
    worker = StreamWorker(
        settings=Settings(data_dir=str(tmp_path / "resilience_data"), ha_enabled=False),
        db=db,
    )

    class _ExplodingCap:
        def __init__(self) -> None:
            self.released = False

        def grab(self) -> bool:
            raise RuntimeError("socket reset unexpectedly")

        def retrieve(self) -> tuple[bool, None]:
            return (False, None)

        def release(self) -> None:
            self.released = True

    exploding_cap = _ExplodingCap()
    r_state: dict[str, object] = {"frame": None, "seq": 0, "alive": True, "error": ""}
    worker._consume_live_capture_loop(exploding_cap, r_state, threading.Lock(), threading.Event())
    assert r_state["alive"] is False
    assert "socket reset unexpectedly" in str(r_state["error"])
    assert exploding_cap.released is True

    # 5. Stale-frame watchdog in _run_loop() recovers from a half-open stalled grab() and resumes inference
    monkeypatch.setattr(StreamWorker, "STREAM_STALL_TIMEOUT_SEC", 0.35)
    monkeypatch.setattr(StreamWorker, "STREAM_FIRST_FRAME_TIMEOUT_SEC", 0.35)
    monkeypatch.setattr(StreamWorker, "OPENCV_OPEN_TIMEOUT_MS", 500)
    monkeypatch.setattr(StreamWorker, "OPENCV_READ_TIMEOUT_MS", 500)
    monkeypatch.setattr(StreamWorker, "_find_vaapi_render_node", staticmethod(lambda *a, **kw: None))

    worker.update_config(
        RuntimeConfig(
            nvr_host="192.168.1.50",
            nvr_user="admin",
            nvr_pass="secret",
            stream_mode="rtsp",
            target_fps=10.0,
            motion_gate_enabled=False,
        )
    )

    infer_counts = {"calls": 0}
    second_session_resumed = threading.Event()

    class _FakeDetector:
        backend = "pytorch"
        requested_backend = "auto"
        fallback_note = ""
        model_name = "yolo26s.pt"
        imgsz = 640
        input_resolution_label = "640x640"

        def __init__(self) -> None:
            from app.detector import TrackStabilizer

            self.stabilizer = TrackStabilizer()

        def detect_and_track(self, frame, imgsz=640, conf=0.35, now_ts=None):
            infer_counts["calls"] += 1
            if cap_attempt["n"] >= 2 and infer_counts["calls"] >= 3:
                second_session_resumed.set()
            return []

        def reset(self) -> None:
            pass

    fake_det = _FakeDetector()
    monkeypatch.setattr(worker, "_ensure_detector", lambda frame_wh=None: fake_det)

    cap_attempt = {"n": 0}
    stall_gate = threading.Event()

    class _StallingThenRecoveringCap:
        def __init__(self, attempt: int) -> None:
            self.attempt = attempt
            self.frames = 0
            self.released = False

        def isOpened(self) -> bool:
            return True

        def set(self, prop: int, val: float) -> bool:
            return True

        def grab(self) -> bool:
            self.frames += 1
            if self.attempt == 1 and self.frames > 2:
                # Simulate a half-open TCP socket where grab() hangs until release() unblocks it
                stall_gate.wait(timeout=5.0)
                return False
            time.sleep(0.02)
            return True

        def retrieve(self) -> tuple[bool, np.ndarray]:
            return (True, np.zeros((48, 64, 3), dtype=np.uint8))

        def release(self) -> None:
            self.released = True
            if self.attempt == 1:
                stall_gate.set()

    def _open_stalling_cap(source: str, **kwargs: object) -> _StallingThenRecoveringCap:
        cap_attempt["n"] += 1
        return _StallingThenRecoveringCap(cap_attempt["n"])

    monkeypatch.setattr(stream_mod, "_open_cv_capture", _open_stalling_cap)

    worker_thread = threading.Thread(target=worker._run_loop, daemon=True)
    worker_thread.start()
    try:
        assert second_session_resumed.wait(timeout=6.0) is True
        live_state = worker.get_live_state()
        assert live_state["reconnect_count"] >= 1
        assert live_state["stream_status"] == "connected"
        assert live_state["last_frame_age_sec"] is not None
        assert cap_attempt["n"] >= 2
    finally:
        worker._stop_event.set()
        worker._config_wake_event.set()
        stall_gate.set()
        worker_thread.join(timeout=3.0)

    # 6. VA-API transient outage vs VA-API-specific failure blacklisting
    db_va = Database(tmp_path / "vaapi_retry.db")
    worker_va = StreamWorker(
        settings=Settings(data_dir=str(tmp_path / "vaapi_retry_data"), ha_enabled=False),
        db=db_va,
    )
    worker_va.update_config(
        RuntimeConfig(
            nvr_host="192.168.1.51",
            nvr_user="admin",
            nvr_pass="secret",
            stream_mode="rtsp",
            target_fps=10.0,
            motion_gate_enabled=False,
        )
    )
    monkeypatch.setattr(
        StreamWorker, "_find_vaapi_render_node", staticmethod(lambda *a, **kw: "/dev/dri/renderD128")
    )
    monkeypatch.setattr(worker_va, "_ensure_detector", lambda frame_wh=None: fake_det)

    va_attempts = {"n": 0}
    va_recovered = threading.Event()
    cv_state_plan = {"open_succeeds": False}

    class _FakeVAAPICap:
        def __init__(self, source: str, render_node: str = "", read_timeout: float = 15.0) -> None:
            va_attempts["n"] += 1
            self.attempt = va_attempts["n"]
            self.frames = 0

        def open(self, timeout: float = 8.0) -> bool:
            # Attempt 1 fails because NVR is rebooting; Attempt 2 succeeds!
            return self.attempt >= 2

        def isOpened(self) -> bool:
            return self.attempt >= 2

        def grab(self) -> bool:
            self.frames += 1
            if self.frames >= 2:
                va_recovered.set()
                worker_va._stop_event.set()
                return False
            time.sleep(0.02)
            return True

        def retrieve(self) -> tuple[bool, np.ndarray]:
            return (True, np.zeros((48, 64, 3), dtype=np.uint8))

        def release(self) -> None:
            pass

    class _FakeFallbackCV:
        def isOpened(self) -> bool:
            return cv_state_plan["open_succeeds"]

        def set(self, prop: int, val: float) -> bool:
            return True

        def grab(self) -> bool:
            time.sleep(0.02)
            return False

        def retrieve(self) -> tuple[bool, None]:
            return (False, None)

        def release(self) -> None:
            pass

    monkeypatch.setattr(stream_mod, "_FFmpegVAAPICapture", _FakeVAAPICap)
    monkeypatch.setattr(stream_mod, "_open_cv_capture", lambda *a, **kw: _FakeFallbackCV())

    va_thread = threading.Thread(target=worker_va._run_loop, daemon=True)
    va_thread.start()
    try:
        assert va_recovered.wait(timeout=5.0) is True
        assert va_attempts["n"] == 2  # VA-API was NOT blacklisted when NVR was offline
        assert worker_va._video_decode_backend == "vaapi"
    finally:
        worker_va._stop_event.set()
        worker_va._config_wake_event.set()
        va_thread.join(timeout=3.0)

    # Now verify VA-API IS blacklisted when VA-API fails while OpenCV opens the same stream
    db_va2 = Database(tmp_path / "vaapi_blacklist.db")
    worker_va2 = StreamWorker(
        settings=Settings(data_dir=str(tmp_path / "vaapi_blacklist_data"), ha_enabled=False),
        db=db_va2,
    )
    worker_va2.update_config(
        RuntimeConfig(
            nvr_host="192.168.1.52",
            nvr_user="admin",
            nvr_pass="secret",
            stream_mode="rtsp",
            target_fps=10.0,
            motion_gate_enabled=False,
        )
    )
    monkeypatch.setattr(worker_va2, "_ensure_detector", lambda frame_wh=None: fake_det)
    va_bl_attempts = {"n": 0}
    cv_bl_attempts = {"n": 0}
    cv_second_open = threading.Event()

    class _AlwaysFailVAAPI(_FakeVAAPICap):
        def open(self, timeout: float = 8.0) -> bool:
            va_bl_attempts["n"] += 1
            return False

    class _OpenThenDropCV:
        def __init__(self) -> None:
            cv_bl_attempts["n"] += 1
            self.idx = cv_bl_attempts["n"]

        def isOpened(self) -> bool:
            if self.idx >= 2:
                cv_second_open.set()
                worker_va2._stop_event.set()
            return True

        def set(self, prop: int, val: float) -> bool:
            return True

        def grab(self) -> bool:
            return False

        def retrieve(self) -> tuple[bool, None]:
            return (False, None)

        def release(self) -> None:
            pass

    monkeypatch.setattr(stream_mod, "_FFmpegVAAPICapture", _AlwaysFailVAAPI)
    monkeypatch.setattr(stream_mod, "_open_cv_capture", lambda *a, **kw: _OpenThenDropCV())

    va_bl_thread = threading.Thread(target=worker_va2._run_loop, daemon=True)
    va_bl_thread.start()
    try:
        assert cv_second_open.wait(timeout=5.0) is True
        assert va_bl_attempts["n"] == 1  # Blacklisted after OpenCV succeeded for the same source
        assert cv_bl_attempts["n"] >= 2
    finally:
        worker_va2._stop_event.set()
        worker_va2._config_wake_event.set()
        va_bl_thread.join(timeout=3.0)

    # 7. _run_http_snap_fallback() stall watchdog triggers reconnect when fetch_frame() hangs
    db_http = Database(tmp_path / "http_stall.db")
    worker_http = StreamWorker(
        settings=Settings(data_dir=str(tmp_path / "http_stall_data"), ha_enabled=False),
        db=db_http,
    )
    worker_http.update_config(
        RuntimeConfig(
            nvr_host="192.168.1.53",
            nvr_user="admin",
            nvr_pass="secret",
            stream_mode="http_snap",
            target_fps=10.0,
        )
    )
    monkeypatch.setattr(StreamWorker, "HTTP_SNAP_STALL_TIMEOUT_SEC", 0.35)
    monkeypatch.setattr(worker_http, "_ensure_detector", lambda frame_wh=None: fake_det)

    http_hang = threading.Event()

    class _HangingSnapClient:
        def __init__(self, *args: object, **kwargs: object) -> None:
            self.calls = 0

        def fetch_frame(self) -> np.ndarray | None:
            self.calls += 1
            if self.calls == 1:
                return np.zeros((48, 64, 3), dtype=np.uint8)
            http_hang.wait(timeout=5.0)
            return None

        def close(self) -> None:
            http_hang.set()

    monkeypatch.setattr(stream_mod, "ReolinkHTTPSnapClient", _HangingSnapClient)
    worker_http._reconnect_event.clear()

    t_http = time.monotonic()
    res_http = worker_http._run_http_snap_fallback()
    elapsed_http = time.monotonic() - t_http
    assert res_http is True
    assert elapsed_http < 2.0
    assert worker_http.get_live_state()["reconnect_count"] >= 1
    assert worker_http.get_live_state()["stream_status"] == "reconnecting"





