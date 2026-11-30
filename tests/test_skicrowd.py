import datetime as dt

import numpy as np
import pandas as pd
import pytest

from skicrowd.calendar_features import calendar_frame, day_flags, key_dates, season_dates, season_of
from skicrowd.calibrate import ParamSpec, data_nll, fit
from skicrowd.config import apply_overrides, ikon_resorts, load_config
from skicrowd.model import add_rankings, build_inputs, run_model
from skicrowd.weather import hourly_to_daily


# ------------------------------------------------------------------ helpers
def synthetic_weather(cfg, dates, snow_days=(), base=80.0):
    stations = {r["station"] for r in cfg["resorts"].values()} | {c["station"] for c in cfg["canyons"].values()}
    rows = []
    for st in stations:
        for d in dates:
            n = 14.0 if d in snow_days else 0.0
            rows.append({"date": d, "station": st, "new_24": n, "new_48": n, "base": base,
                         "temp_ski": 25.0, "rain": 0, "swe_24": n / 12, "wind": 0})
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def cfg():
    return load_config(use_calibrated=False)


# ----------------------------------------------------------------- calendar
def test_key_dates_2026_27():
    k = key_dates(2027)
    assert k["thanksgiving"] == dt.date(2026, 11, 26)
    assert k["mlk"] == dt.date(2027, 1, 18)
    assert k["presidents"] == dt.date(2027, 2, 15)
    assert k["easter"] == dt.date(2027, 3, 28)
    assert season_of(dt.date(2026, 11, 20)) == 2027


def test_holiday_flags():
    assert day_flags(dt.date(2026, 12, 28))["peak_holiday_week"]
    assert day_flags(dt.date(2027, 2, 13))["presidents_wknd"]
    assert not day_flags(dt.date(2027, 2, 2))["holiday_period"]


# ------------------------------------------------------------------ weather
def test_hourly_to_daily_detects_storm_and_rejects_stuck_sensor():
    t = pd.date_range("2025-01-01", "2025-01-06 23:00", freq="h")
    depth = np.full(len(t), 50.0)
    swe = np.full(len(t), 15.0)
    precip = np.full(len(t), 20.0)
    storm = (t >= "2025-01-03 18:00") & (t < "2025-01-04 06:00")
    k = storm.cumsum()
    depth = depth + np.where(t >= "2025-01-03 18:00", np.minimum(k, 12), 0) * 1.0      # +12"
    precip = precip + np.where(t >= "2025-01-03 18:00", np.minimum(k, 12), 0) * 0.08   # +0.96" water
    swe = swe + np.where(t >= "2025-01-03 18:00", np.minimum(k, 12), 0) * 0.08
    depth[(t >= "2025-01-05")] = 285.0  # sensor sticks at an error value
    h = pd.DataFrame({"time": t, "swe": swe, "depth": depth, "precip": precip, "temp": 20.0})
    d = hourly_to_daily(h)
    assert d.loc["2025-01-04", "new_24"] >= 10
    assert d.loc["2025-01-02", "new_24"] == 0
    assert d.loc["2025-01-06", "base"] < 100          # stuck value rejected


# -------------------------------------------------------------------- model
def test_saturday_busier_than_tuesday_and_closed_is_nan(cfg):
    dates = pd.date_range("2025-01-20", "2025-02-02")  # after MLK, no holidays
    w = synthetic_weather(cfg, dates)
    res = run_model(cfg, build_inputs(cfg, dates, w))
    ik = res[res["resort"].isin(ikon_resorts(cfg))]
    tue = ik[ik["date"] == "2025-01-28"]["crowd_index"].mean()
    sat = ik[ik["date"] == "2025-02-01"]["crowd_index"].mean()
    assert sat > tue * 1.3
    early = pd.date_range("2024-11-01", "2024-11-05")
    r2 = run_model(cfg, build_inputs(cfg, early, synthetic_weather(cfg, early)))
    assert r2["crowd_index"].isna().all()


def test_powder_pulls_people_to_little_cottonwood(cfg):
    dates = pd.date_range("2025-02-03", "2025-02-07")
    calm = run_model(cfg, build_inputs(cfg, dates, synthetic_weather(cfg, dates)))
    pow_ = run_model(cfg, build_inputs(cfg, dates, synthetic_weather(cfg, dates, snow_days={dates[2]})))
    get = lambda r, x: r[(r["date"] == dates[2]) & (r["resort"] == x)]["visitors"].item()
    assert get(pow_, "alta") > get(calm, "alta")
    assert pow_[pow_["date"] == dates[2]]["visitors"].sum() > calm[calm["date"] == dates[2]]["visitors"].sum()


def test_rankings_cover_open_ikon(cfg):
    dates = pd.date_range("2025-02-03", "2025-02-04")
    res = add_rankings(run_model(cfg, build_inputs(cfg, dates, synthetic_weather(cfg, dates))), ikon_resorts(cfg))
    day = res[(res["date"] == dates[0]) & res["rank"].notna()]
    assert sorted(day["rank"]) == list(range(1, len(ikon_resorts(cfg)) + 1))


def test_equilibrium_converged(cfg):
    dates = season_dates(2025, "12-15", "03-15")
    w = synthetic_weather(cfg, dates, snow_days=set(dates[::9]))
    inp = build_inputs(cfg, dates, w)
    a = run_model(cfg, inp)["crowd_index"]
    b = run_model(cfg, inp, iters=600)["crowd_index"]
    assert (a - b).abs().max() < 8


# --------------------------------------------------------------- calibrate
def test_affine_nll_is_scale_invariant():
    obs = pd.DataFrame({"kind": ["crowd_rating"] * 5, "value": [2, 4, 6, 8, 9], "weight": 1.0})
    x = np.array([0.2, 0.4, 0.6, 0.8, 0.95])
    n1, _ = data_nll(obs, x)
    n2, _ = data_nll(obs.assign(value=obs["value"] * 10 + 3), x)
    assert abs((n2 - n1) - 5 * np.log(10)) < 1e-6  # only the units change


def test_fit_moves_toward_truth(cfg):
    dates = season_dates(2025, "12-20", "03-15")
    w = synthetic_weather(cfg, dates, snow_days=set(dates[::6]))
    truth = apply_overrides(cfg, {"resorts.snowbasin.capacity_scale": 0.6})
    tr = run_model(truth, build_inputs(truth, dates, w))
    tr = tr[tr["resort"].isin(ikon_resorts(cfg)) & tr["open"]].sample(250, random_state=1)
    obs = pd.DataFrame({"date": tr["date"].to_numpy(), "resort": tr["resort"].to_numpy(),
                        "kind": "crowd_rating", "value": 1 + 6 * tr["load"].to_numpy(), "weight": 1.0})
    spec = [ParamSpec("resorts.snowbasin.capacity_scale", "log", 0.5)]
    fitted, _, _ = fit(obs, w, cfg=cfg, specs=spec, verbose=False)
    assert fitted["resorts.snowbasin.capacity_scale"] < 0.8


# ------------------------------------------------------------- udot / collect
def test_udot_up_direction_and_observations():
    from skicrowd import udot
    dates = pd.date_range("2024-01-06", "2024-02-25")
    rows = []
    for d in dates:
        for direction, am, pm in (("PDir", 400, 60), ("NDir", 50, 380)):
            r = {"station": 317, "date": d, "direction": direction, "holiday": None}
            for h in range(24):
                r[f"Z{h:02d}00"] = am if 7 <= h <= 10 else pm if 15 <= h <= 17 else 20
            rows.append(r)
    h = pd.DataFrame(rows)
    assert udot.up_direction(h) == {317: "PDir"}
    d = udot.ski_daily(h, out_path=None)
    obs = udot.to_observations(d)
    assert (obs["kind"] == "canyon_vehicles").all() and (obs["resort"] == "LCC").all()
    assert obs["value"].iloc[0] == 4 * 400 + 5 * 20


def test_collect_parsing_roi_and_summary(tmp_path):
    from skicrowd import collect
    page = ('<h2 class="cams-section-title"><a><span>Snowbird</span></a></h2>'
            '<img src="https://www.skiutah.com/files/blob/webcam/894457031?_ts=20270109170000" class="x" alt="Tram Maze"/>')
    found = collect.resolve_skiutah(page)
    hit = collect.match_cam({"section": "Snowbird", "title": "Tram Maze"}, found)
    assert hit["url"].endswith("/894457031") and hit["ts"] == "20270109170000"
    assert collect.in_roi(0.5, 0.5, [[0, 0], [1, 0], [1, 1], [0, 1]])
    assert not collect.in_roi(0.5, 0.5, [[0, 0], [0.4, 0], [0.4, 0.4], [0, 0.4]])
    times = pd.date_range("2027-01-09 16:30", periods=6, freq="20min", tz="UTC")  # 9:30-11:10 MST
    pd.DataFrame({"image_time": times.astype(str), "image_ts": range(6), "camera": "snowbird:Tram Maze",
                  "resort": "snowbird", "kind": "lift_line", "usable": 1, "people": [10, 20, 30, 40, 50, 60],
                  "vehicles": 0}).to_csv(tmp_path / "webcam_counts.csv", index=False)
    obs = collect.summarize(tmp_path)
    assert len(obs) == 1 and obs["value"].iloc[0] == 35 and obs["kind"].iloc[0] == "webcam_count"


# ----------------------------------------------------------------- status
SNOWREPORT_SNIPPET = """
<li class="row"><div class="col title"><a href="https://www.skiutah.com/members/solitude/snowreport">Solitude</a></div>
  <div class="col-2 value bold ">8"</div><div class="col-2 value">29"</div></li>
<li class="row"><div class="col title"><a href="https://www.skiutah.com/members/snowbird/snowreport">Snowbird</a></div>
  <div class="col-4 col-md-6 col-lg-4 override">Opening Nov 27</div></li>
<li class="row"><div class="col title"><a href="https://www.skiutah.com/members/park-city-mountain/snowreport">Park City</a></div>
  <div class="col-4 override">Opening Day TBA</div></li>
<li class="row"><div class="col title"><a href="https://www.skiutah.com/members/deer-valley/snowreport">Deer Valley</a></div>
  <div class="col-4 override">Opening Jan 3</div></li>
"""


def test_parse_snowreport():
    from skicrowd.status import parse_snowreport
    st = parse_snowreport(SNOWREPORT_SNIPPET, dt.date(2026, 11, 20))
    assert st["solitude"]["status"] == "open"
    assert st["snowbird"] == {"status": "opening", "date": "2026-11-27", "raw": "Opening Nov 27"}
    assert st["park_city"]["status"] == "tba"
    assert st["deer_valley"]["date"] == "2027-01-03"  # rolls into next year


def test_operating_status_overrides_snow_guess(cfg):
    from skicrowd.status import parse_snowreport
    dates = pd.date_range("2026-11-15", "2026-12-10")
    w = synthetic_weather(cfg, dates, base=90.0)   # deep snow: snow model alone would open everything
    st = {"season": 2027, "as_of": "2026-11-20",
          "resorts": parse_snowreport(SNOWREPORT_SNIPPET, dt.date(2026, 11, 20))}
    c = dict(cfg, operating=st)
    res = run_model(c, build_inputs(c, dates, w)).set_index(["date", "resort"])["open"]
    assert res[(pd.Timestamp("2026-11-21"), "solitude")]
    assert not res[(pd.Timestamp("2026-11-26"), "snowbird")]
    assert res[(pd.Timestamp("2026-11-27"), "snowbird")]
    assert not res[(pd.Timestamp("2026-12-10"), "deer_valley")]   # opens Jan 3
    assert not res[(pd.Timestamp("2026-11-20"), "park_city")]     # TBA -> closed today


# ---------------------------------------------------------------- intraday
def _synthetic_canyon_hourly():
    """Cars go up 7-10am and come down 2-5pm."""
    rows = []
    for d in pd.date_range("2025-01-06", "2025-02-28"):
        weekend = d.weekday() >= 5
        for direction, active in (("PDir", range(7, 11)), ("NDir", range(14, 18))):
            r = {"station": 317, "date": d, "direction": direction, "holiday": None}
            for h in range(24):
                r[f"Z{h:02d}00"] = (500 if weekend else 250) if h in active else 10
            rows.append(r)
    return pd.DataFrame(rows)


def test_intraday_profiles_and_hourly(cfg, tmp_path, monkeypatch):
    from skicrowd import intraday
    monkeypatch.setattr(intraday, "PROFILE_PATH", tmp_path / "prof.csv")
    monkeypatch.setattr(intraday, "WEBCAM_FIT_PATH", tmp_path / "nofit.json")
    w = synthetic_weather(cfg, pd.date_range("2025-01-01", "2025-03-01"))
    prof = intraday.build_profiles(_synthetic_canyon_hourly(), w)
    lcc = prof[(prof.region == "LCC") & (prof.daytype == "weekday") & (prof.snow == "normal")].set_index("hour")
    assert lcc.loc[11, "occupancy"] > 0.9 and lcc.loc[19, "occupancy"] < 0.1     # all up by 11, gone by 7pm
    assert lcc.loc[8, "arrivals"] > lcc.loc[15, "arrivals"]
    res = pd.DataFrame({"date": pd.to_datetime(["2025-01-15", "2025-01-15"]), "resort": ["alta", "brighton"],
                        "crowd_index": [100.0, 100.0], "new_24": [0.0, 0.0]})
    hr = intraday.hourly(res, cfg, prof)
    alta = hr[hr.resort == "alta"].set_index("hour")["crowd_index"]
    assert abs(alta.max() - 100) < 1e-6 and alta.loc[15] < alta.loc[10]       # afternoon quieter than peak
    assert hr[(hr.resort == "alta")]["hour"].max() < 16                       # no night skiing at Alta
    assert hr[(hr.resort == "brighton")]["hour"].max() >= 16                  # Brighton night skiing in Jan
    bw = intraday.best_windows(hr)
    assert set(bw["resort"]) == {"alta", "brighton"}


def test_brighton_night_skiing_season(cfg):
    from skicrowd.intraday import _night_open
    b = cfg["resorts"]["brighton"]
    assert not _night_open(b, pd.Timestamp("2026-11-28"))   # before mid-December
    assert _night_open(b, pd.Timestamp("2027-01-13"))       # Wednesday in January
    assert not _night_open(b, pd.Timestamp("2027-01-17"))   # Sunday


def test_collector_flags_frozen_frames(tmp_path, monkeypatch):
    import io
    from PIL import Image
    from skicrowd import collect
    buf = io.BytesIO()
    Image.effect_noise((320, 180), 60).convert("RGB").save(buf, "JPEG")
    raw = buf.getvalue()
    page = ('<h2 class="cams-section-title"><a><span>Snowbird</span></a></h2>'
            '<img src="https://www.skiutah.com/files/blob/webcam/1?_ts={ts}" class="x" alt="Tram Maze"/>')
    state = {"ts": "20270109170000"}
    monkeypatch.setattr(collect, "load_cams", lambda: [{"resort": "snowbird", "section": "Snowbird",
                                                        "title": "Tram Maze", "kind": "lift_line"}])
    monkeypatch.setattr(collect, "_get", lambda url, timeout=30: page.format(**state).encode() if "webcams" in url else raw)
    monkeypatch.setattr(collect.udot, "fetch_live", lambda: (_ for _ in ()).throw(RuntimeError("offline")))
    monkeypatch.setattr("skicrowd.status.fetch_status", lambda: (_ for _ in ()).throw(RuntimeError("offline")))
    monkeypatch.setattr(collect.lift_status, "fetch", lambda **kw: [])   # tests never hit live sites

    class Stub:
        def count(self, img, roi=None):
            return {"people": 3, "vehicles": 0}
    collect.run(tmp_path, detector=Stub(), verbose=False)
    state["ts"] = "20270109172000"               # new timestamp, identical picture
    collect.run(tmp_path, detector=Stub(), verbose=False)
    rows = pd.read_csv(tmp_path / "webcam_counts.csv")
    assert list(rows["usable"]) == [1, 0] and list(rows["frozen"]) == [0, 1]


# ------------------------------------------------------- collector schedule
def test_collector_chain_timing():
    from zoneinfo import ZoneInfo
    from skicrowd.schedule import MAX_WAIT_S, in_window, next_collection, wait_seconds
    mt = ZoneInfo("America/Denver")
    at = lambda *a: dt.datetime(*a, tzinfo=mt)  # noqa: E731
    assert in_window(at(2026, 11, 21, 9, 30)) and not in_window(at(2026, 11, 21, 17, 0))
    assert not in_window(at(2026, 7, 4, 10, 0))
    # mid-day: next 20-minute slot
    assert next_collection(at(2026, 11, 21, 9, 33)) == at(2026, 11, 21, 9, 40)
    assert wait_seconds(at(2026, 11, 21, 9, 33)) == 7 * 60
    # end of day hands off toward 7am, never longer than one job may run
    assert next_collection(at(2026, 11, 21, 16, 50)) == at(2026, 11, 22, 7, 0)
    assert wait_seconds(at(2026, 11, 21, 16, 50)) == MAX_WAIT_S
    assert next_collection(at(2026, 11, 22, 3, 0)) == at(2026, 11, 22, 7, 0)
    # season over after April 30
    assert next_collection(at(2027, 4, 30, 16, 55)) is None
    assert wait_seconds(at(2027, 5, 2, 10, 0)) is None


# --------------------------------------------------------------- lift status
FIX = __import__("pathlib").Path(__file__).parent / "fixtures"


@pytest.mark.parametrize("resort,n_lifts,expect_open", [
    ("solitude", 10, {"Link", "Moonbeam Express", "Magic Carpet"}),   # Nov 22 2026: 3 of 10 running
    ("deer_valley", 33, set()),                                       # pre-season
    ("alta", 5, set()),
    ("snowbasin", 13, set()),
    ("snowbird", 14, set()),        # page text from the GitHub collector run
    ("brighton", 8, set()),         # icons only; "0 of 8 open" -> all closed
])
def test_lift_pages_parse(resort, n_lifts, expect_open):
    from skicrowd.lifts import parse
    lifts = parse(resort, (FIX / f"lifts_{resort}.txt").read_text())
    assert len(lifts) == n_lifts
    assert {x.lift for x in lifts if x.status == "open"} == expect_open
    assert all(x.status in {"open", "closed", "hold", "scheduled"} for x in lifts)


def test_brighton_mixed_day_is_unknown_not_guessed():
    from skicrowd.lifts import parse
    import re
    text = re.sub(r"(Lifts Open\s*\n)0(\s*\n)", r"\g<1>3\2", (FIX / "lifts_brighton.txt").read_text(), count=1)
    assert {x.status for x in parse("brighton", text)} == {"unknown"}


def test_lift_matching_and_closed_lift_counts_dropped(tmp_path):
    from skicrowd import collect, lifts
    rows = [{"resort": "solitude", "lift": "Moonbeam Express", "status": "open"},
            {"resort": "solitude", "lift": "Apex Express", "status": "closed"},
            {"resort": "snowbird", "lift": "Aerial Tram", "status": "open"}]
    assert lifts.is_open(rows, "solitude", "Moonbeam Express") == 1
    assert lifts.is_open(rows, "solitude", "Apex Express") == 0
    assert lifts.is_open(rows, "snowbird", "Tram") == 1          # whole-word match
    assert lifts.is_open(rows, "solitude", "Summit Express") == ""
    times = pd.date_range("2027-01-09 16:30", periods=4, freq="20min", tz="UTC")
    pd.DataFrame({"image_time": list(times.astype(str)) * 2, "image_ts": range(8),
                  "camera": ["solitude:Moonbeam Lift Line"] * 4 + ["solitude:Apex Express Lift"] * 4,
                  "resort": "solitude", "kind": "lift_line", "usable": 1, "people": [40] * 4 + [8] * 4,
                  "vehicles": 0, "lift_open": [1] * 4 + [0] * 4}).to_csv(tmp_path / "webcam_counts.csv", index=False)
    obs = collect.summarize(tmp_path)
    assert list(obs["source"]) == ["cam_solitude_moonbeam_lift_line"]   # Apex (closed) dropped


# ------------------------------------------------------------------ dashboard
def test_nowcast_compares_live_cars_with_model_expectation():
    import tomllib
    from skicrowd import dashboard
    from skicrowd.config import CALIBRATED_PATH
    fit_ = tomllib.loads(CALIBRATED_PATH.read_text())["fit"]["canyon_vehicles|udot_322"]
    visitors, t = 9000.0, 11.0
    expected = (fit_["intercept"] + fit_["slope"] * visitors) * dashboard._profile_share("BCC", "weekend", "normal", t)
    assert dashboard.nowcast(round(expected), visitors, "BCC", "weekend", "normal", t) == pytest.approx(1.0, abs=0.01)
    assert dashboard.nowcast(round(expected * 1.3), visitors, "BCC", "weekend", "normal", t) == pytest.approx(1.3, abs=0.01)
    assert dashboard.nowcast(round(expected * 5), visitors, "BCC", "weekend", "normal", t) == 1.8      # clipped
    assert dashboard.nowcast(500, visitors, "BCC", "weekend", "normal", 7.0) is None                     # too early


def test_dashboard_build_splits_canyon_cars_and_writes_site(tmp_path):
    from skicrowd import dashboard
    cfg = load_config(use_calibrated=True, use_status=False)
    day = dt.date(2027, 1, 16)                                           # a Saturday mid-season
    w = synthetic_weather(cfg, pd.date_range("2026-10-01", day, freq="D"))
    now = dt.datetime(2027, 1, 16, 10, 40, tzinfo=dashboard.MT)
    utc = lambda h, m: dt.datetime(2027, 1, 16, h, m, tzinfo=dashboard.MT).astimezone(dt.timezone.utc).isoformat()
    pd.DataFrame([{"observed_at": utc(h, 0), "canyon": c, "net_vehicles_in_canyon": v * (h - 6),
                   "collected_at": utc(h, 5)} for h in (7, 8, 9, 10, 11) for c, v in (("LCC", 400), ("BCC", 350))]
                 ).to_csv(tmp_path / "canyon_live.csv", index=False)
    pd.DataFrame([{"collected_at": utc(10, 30), "resort": "solitude", "lift": n, "status": s, "raw": s}
                  for n, s in (("Moonbeam Express", "open"), ("Apex Express", "closed"))]
                 ).to_csv(tmp_path / "lift_status.csv", index=False)
    pd.DataFrame([{"collected_at": utc(10, 30), "image_time": utc(10, 25), "image_ts": "", "camera": "solitude:Moonbeam Lift Line",
                   "resort": "solitude", "kind": "lift_line", "usable": 1, "brightness": 120, "sharpness": 900,
                   "people": 42, "vehicles": 0, "image_sha1": "x", "frozen": "", "lift_open": 1}]
                 ).to_csv(tmp_path / "webcam_counts.csv", index=False)

    site = dashboard.build(cfg, w, tmp_path, now=now)
    r = site["resorts"]
    # LCC at 10:00 measured 1,600 cars (the 11:00 reading is in the future and ignored)
    assert site["canyons"]["LCC"]["latest"] == 1600
    lcc = [k for k in r if r[k]["canyon"] == "LCC" and r[k]["open_today"]]
    assert sum(r[k]["est_cars"] for k in lcc) == pytest.approx(1600, abs=len(lcc))
    assert r["solitude"]["lifts"]["open"] == 1 and r["solitude"]["cams"][0]["latest"] == 42
    for k in ("deer_valley", "snowbasin"):                               # no live counter: model only
        assert r[k]["nowcast_ratio"] is None and r[k]["est_cars"] is None
    assert len(site["week"]) == 7 and site["now_hour"] == 10
    open_now = {k: v["crowd_now"] for k, v in r.items() if v["crowd_now"] is not None}
    assert site["best_now"] == min(open_now, key=open_now.get)
    out = dashboard.write_site(site, tmp_path / "site", calendar_html="<p>cal</p>")
    assert (out / "index.html").exists() and (out / "calendar.html").read_text().startswith("<!doctype html>")
    assert json_roundtrip(out / "data.json")["today"] == "2027-01-16"


def json_roundtrip(path):
    import json
    return json.loads(path.read_text())


def _split_fixture(tmp_path, n_days, today_people):
    """n_days past days with Brighton + Solitude both running, then today.
    Solitude's Moonbeam cam sees 30 people per 1,500 canyon cars at 10am."""
    from skicrowd import dashboard
    days = [dt.date(2027, 1, 1) + dt.timedelta(days=i) for i in range(n_days + 1)]
    utc = lambda d, h, m: dt.datetime(d.year, d.month, d.day, h, m, tzinfo=dashboard.MT).astimezone(dt.timezone.utc).isoformat()
    canyon, lifts, cams = [], [], []
    for i, d in enumerate(days):
        people = today_people if d == days[-1] else 30
        canyon.append({"observed_at": utc(d, 10, 0), "canyon": "BCC", "net_vehicles_in_canyon": 1500, "collected_at": utc(d, 10, 5)})
        for r, lift in (("brighton", "Milly Express"), ("solitude", "Moonbeam Express")):
            lifts.append({"collected_at": utc(d, 10, 5), "resort": r, "lift": lift, "status": "open", "raw": "open"})
        cams.append({"collected_at": utc(d, 10, 5), "image_time": utc(d, 10, 2), "image_ts": "", "camera": "solitude:Moonbeam Lift Line",
                     "resort": "solitude", "kind": "lift_line", "usable": 1, "brightness": 120, "sharpness": 900,
                     "people": people, "vehicles": 0, "image_sha1": f"s{i}", "frozen": 0, "lift_open": 1})
        # Brighton's feed is stuck: the same picture every day
        cams.append({**cams[-1], "camera": "brighton:Main Parking Lot", "resort": "brighton", "kind": "parking",
                     "people": 0, "vehicles": 27, "image_sha1": "promo", "lift_open": ""})
    pd.DataFrame(canyon).to_csv(tmp_path / "canyon_live.csv", index=False)
    pd.DataFrame(lifts).to_csv(tmp_path / "lift_status.csv", index=False)
    pd.DataFrame(cams).to_csv(tmp_path / "webcam_counts.csv", index=False)
    return dt.datetime(days[-1].year, days[-1].month, days[-1].day, 10, 20, tzinfo=dashboard.MT)


def test_webcam_split_moves_share_once_it_has_enough_history(tmp_path):
    from skicrowd import dashboard
    now = _split_fixture(tmp_path, n_days=dashboard.SPLIT_MIN_DAYS, today_people=60)
    sig = dashboard.split_signals(tmp_path, now, "BCC", ["brighton", "solitude"])
    assert sig["method"] == "webcams" and sig["days"] == dashboard.SPLIT_MIN_DAYS
    assert sig["index"]["solitude"] == pytest.approx(63 / 33, rel=0.01)
    assert "brighton" not in sig["index"]                        # stuck feed ignored
    share = dashboard.adjusted_shares({"brighton": 0.55, "solitude": 0.45}, sig["index"])
    assert share["solitude"] > 0.5 and sum(share.values()) == pytest.approx(1.0)


def test_webcam_split_waits_for_history_and_ignores_stuck_feeds(tmp_path):
    from skicrowd import dashboard
    now = _split_fixture(tmp_path, n_days=3, today_people=60)
    sig = dashboard.split_signals(tmp_path, now, "BCC", ["brighton", "solitude"])
    assert sig["method"] == "model" and sig["days"] == 3 and sig["index"] == {}
    rows = dashboard.cam_rows(tmp_path)
    assert "brighton:Main Parking Lot" not in set(rows["camera"])


def test_brighton_status_icons_decoded():
    from pathlib import Path
    from skicrowd.lifts import parse_brighton_html
    lifts = parse_brighton_html((Path(__file__).parent / "fixtures" / "lifts_brighton_mixed.html").read_text())
    assert len(lifts) == 8                                       # page summary: "Lifts Open 2 of 8"
    assert sorted(x.lift for x in lifts if x.status == "open") == ["Explorer", "Majestic"]
    assert all(x.status in ("open", "closed") for x in lifts)


# ------------------------------------------------------------ runs and maps
def _fixture(name):
    from pathlib import Path
    return (Path(__file__).parent / "fixtures" / name).read_text()


def test_run_status_parsers():
    from skicrowd import runs
    sol = runs.parse_text("solitude", _fixture("runs_solitude.txt"))
    ski = [x for x in sol if x["kind"] in ("run", "park")]
    assert sum(x["status"] == "open" for x in ski) == 7                     # page: "7/82 OPEN" trails
    assert {x["name"] for x in ski if x["status"] == "open"} >= {"Dean's Dash", "Main Street", "Wall Street"}
    assert next(x for x in sol if x["name"] == "Dean's Dash")["group"] == "Moonbeam Area"
    assert all(x["kind"] == "nordic" for x in sol if x["group"] == "Nordic")
    sb = runs.parse_text("snowbasin", _fixture("runs_snowbasin.txt"))
    assert {"John Paul", "Needles", "Porcupine", "Strawberry"} <= {x["group"] for x in sb}
    assert any(x["name"] == "119" for x in sb)                              # names can be numbers
    alta = runs.parse_alta(_fixture("runs_alta.txt"))
    assert next(x for x in alta if x["name"] == "Ballroom")["group"] == "Collins"
    bri = runs.parse_brighton(_fixture("runs_brighton.html"))
    maj = [x for x in bri if x["group"] == "Majestic"]
    assert sum(x["status"] == "open" for x in bri) == 16 and sum(x["status"] == "open" for x in maj) == 12
    assert next(x for x in bri if x["name"] == "Explorer Main")["groomed"]


def _toy_osm():
    """A lift going uphill (north), two runs from its top back to its bottom,
    and one run elsewhere."""
    lat0, lon0 = 40.6, -111.6
    m = 1 / 111000
    g = lambda pts: [{"lat": lat0 + y * m, "lon": lon0 + x * m / 0.76} for x, y in pts]
    return [
        {"type": "way", "id": 1, "tags": {"aerialway": "chair_lift", "name": "Test Express"}, "geometry": g([(0, 0), (0, 1000)])},
        {"type": "way", "id": 10, "tags": {"piste:type": "downhill", "name": "Left Run", "piste:difficulty": "easy"},
         "geometry": g([(0, 1010), (-150, 500), (-10, 5)])},
        {"type": "way", "id": 11, "tags": {"piste:type": "downhill", "name": "Right Run", "piste:difficulty": "advanced"},
         "geometry": g([(20, 990), (200, 400), (15, -10)])},
        {"type": "way", "id": 12, "tags": {"piste:type": "downhill", "name": "Far Run"},
         "geometry": g([(3000, 1000), (3000, 0)])},
    ]


def test_map_build_finds_runs_served_by_each_lift():
    from skicrowd.resort_maps import build_resort
    m = build_resort("test", _toy_osm())
    lift = m["lifts"][0]
    names = {m["runs"][i]["name"] for i in lift["laps"]}
    assert names == {"Left Run", "Right Run"}


def test_companion_joins_status_map_and_cameras(monkeypatch):
    from skicrowd import companion
    from skicrowd.resort_maps import build_resort
    m = build_resort("solitude", _toy_osm())
    monkeypatch.setattr(companion, "_cams_config", lambda: [
        {"resort": "solitude", "title": "Test Lift Line", "kind": "lift_line", "lift": "Test Express"}])
    lift_rows = [{"lift": "TEST EXPRESS", "status": "open"}]
    run_rows = [{"name": "Left Run", "status": "open", "group": None, "kind": "run", "difficulty": None, "groomed": True},
                {"name": "Right Run", "status": "closed", "group": None, "kind": "run", "difficulty": None, "groomed": False}]
    cams_now = [{"title": "Test Lift Line", "latest": 12, "time": "9:40 AM", "lift_open": True}]
    v = companion.resort_view("solitude", lift_rows, run_rows, cams_now,
                              {"solitude:Test Lift Line": {"url": "https://example/cam.jpg"}}, map_=m)
    lift = v["lifts"][0]
    assert lift["runs_open"] == 1 and lift["runs"][0]["name"] == "Left Run" and lift["runs"][0]["groomed"]
    assert lift["runs"][0]["difficulty"] == "easy"                        # from the map
    assert lift["cams"] == ["solitude:Test Lift Line"]
    cam = v["cams"][0]
    assert cam["pos"] == m["lifts"][0]["coords"][0] and cam["latest"] == 12 and cam["url"]
    assert {r["name"]: r["status"] for r in v["map"]["runs"]} == {"Left Run": "open", "Right Run": "closed", "Far Run": None}
    assert v["runs_open"] == 1 and v["runs_total"] == 2


def test_map_orientation_and_neighbouring_resorts():
    from skicrowd.resort_maps import _assign, build_resort, uphill_bearing
    # toy lift climbs due north -> uphill bearing 0; one climbing south-west -> 225
    assert build_resort("test", _toy_osm())["bearing"] == 0
    assert uphill_bearing([{"type": "chair_lift", "coords": [[40.6, -111.6], [40.59, -111.6131]]}]) == 225
    # a lift inside a neighbouring resort's outline is not ours, even when we're the only resort listed
    box = lambda la, lo: [{"lat": la, "lon": lo}, {"lat": la + .01, "lon": lo}, {"lat": la + .01, "lon": lo + .01},
                          {"lat": la, "lon": lo + .01}, {"lat": la, "lon": lo}]
    els = [{"type": "way", "id": 1, "tags": {"landuse": "winter_sports", "name": "Deer Valley Resort"}, "geometry": box(40.60, -111.50)},
           {"type": "way", "id": 2, "tags": {"landuse": "winter_sports", "name": "Park City Mountain"}, "geometry": box(40.62, -111.53)},
           {"type": "way", "id": 3, "tags": {"aerialway": "chair_lift", "name": "Ours"},
            "geometry": [{"lat": 40.602, "lon": -111.495}, {"lat": 40.605, "lon": -111.495}, {"lat": 40.608, "lon": -111.495}]},
           {"type": "way", "id": 4, "tags": {"aerialway": "chair_lift", "name": "Theirs"},
            "geometry": [{"lat": 40.622, "lon": -111.525}, {"lat": 40.625, "lon": -111.525}, {"lat": 40.628, "lon": -111.525}]}]
    got = _assign(els, ["deer_valley"])["deer_valley"]
    assert [e["tags"]["name"] for e in got] == ["Ours"]


def test_trail_map_positions_follow_live_lift_status():
    from skicrowd import companion
    trail = {"image": "https://example/map.jpg", "width": 1000, "height": 600, "page": "x",
             "lifts": {"Powderhorn 2": [[500, 550], [450, 100]], "Moonbeam Express": [[700, 560], [720, 300]]}}
    lifts = [{"name": "MOONBEAM EXPRESS", "status": "open"}, {"name": "POWDERHORN II", "status": "closed"}]
    cams = [{"id": "solitude:Moonbeam Lift Line", "lift": "Moonbeam Express"},
            {"id": "solitude:Moonbeam Parking Lot", "near_lift": "Moonbeam Express"}]
    v = companion.trail_view(trail, lifts, cams, {})
    by = {l["name"]: l for l in v["lifts"]}
    assert by["MOONBEAM EXPRESS"]["status"] == "open" and by["MOONBEAM EXPRESS"]["i"] == 0
    assert by["POWDERHORN II"]["pts"] == [[500, 550], [450, 100]]           # "II" on the page, "2" on the map
    pins = {p["id"]: p["xy"] for p in v["pins"]}
    assert pins["solitude:Moonbeam Lift Line"] == [700, 560]               # at the lift's bottom terminal
    assert pins["solitude:Moonbeam Parking Lot"] != [700, 560]             # beside it
    assert companion.trail_view(None, lifts, cams, {}) is None


# ------------------------------------------------------------------ history
def test_history_past_days_and_comparisons(tmp_path, monkeypatch):
    from skicrowd import dashboard, history
    my = tmp_path / "my_days.csv"
    my.write_text("date,resort,arrive,leave,notes\n2027-01-09,solitude,09:00,12:00,powder morning\n")
    monkeypatch.setattr(history, "MY_DAYS", my)
    cfg = load_config(use_calibrated=True, use_status=False)
    days = [dt.date(2027, 1, 9), dt.date(2027, 1, 10)]
    w = synthetic_weather(cfg, pd.date_range("2026-10-01", "2027-01-16", freq="D"))
    utc = lambda d, h: dt.datetime(d.year, d.month, d.day, h, 0, tzinfo=dashboard.MT).astimezone(dt.timezone.utc).isoformat()
    rows = [{"observed_at": utc(d, h), "canyon": c, "net_vehicles_in_canyon": k * min(h - 6, 6) * 300,
             "collected_at": utc(d, h)} for k, d in enumerate(days, 1) for h in range(7, 17) for c in ("LCC", "BCC")]
    pd.DataFrame(rows).to_csv(tmp_path / "canyon_live.csv", index=False)
    now = dt.datetime(2027, 1, 16, 8, 0, tzinfo=dashboard.MT)
    site = dashboard.build(cfg, w, tmp_path, now=now)
    h = site["_history"]
    got = {d["date"]: d for d in h["days"]}
    assert set(got) == {"2027-01-09", "2027-01-10"}
    assert got["2027-01-10"]["canyons"]["BCC"]["peak"] == 3600 and got["2027-01-09"]["canyons"]["BCC"]["peak"] == 1800
    sol9, sol10 = got["2027-01-09"]["resorts"]["solitude"], got["2027-01-10"]["resorts"]["solitude"]
    assert sol9["measured"] and sol10["crowd"] > sol9["crowd"]          # twice the cars, more crowded
    assert got["2027-01-09"]["mine"]["notes"] == "powder morning"
    up = {u["date"]: u for u in h["upcoming"]}
    assert up["2027-01-16"]["canyons"]["BCC"] > 0
    assert up["2027-01-16"]["like"]["solitude"]["mine"]["date"] == "2027-01-09"


def test_udot_hourly_rebuilds_cars_in_canyon():
    from skicrowd import history
    c = history.curves_udot([dt.date(2025, 2, 22)])[dt.date(2025, 2, 22)]
    bcc = dict(c["BCC"])
    assert bcc["06:00"] < bcc["10:00"] < bcc["13:00"] and bcc["13:00"] > bcc["18:00"]


def test_snowbird_open_lifts_and_hidden_run_tables():
    from pathlib import Path
    from skicrowd import lifts, runs
    fx = Path(__file__).parent / "fixtures"
    got = {x.lift: x.status for x in lifts.parse("snowbird", (fx / "lifts_snowbird_open.txt").read_text())}
    # the page shows running lifts as "<type> <hours>" (no word "open"); "5 of 14" were running
    assert sorted(k for k, v in got.items() if v == "open") == ["Aerial Tram", "Chickadee", "Gadzoom", "Little Cloud", "Wilbere"]
    assert len(got) == 14
    markup = (fx / "runs_snowbird.html").read_text()
    r = runs.parse_snowbird(lifts.snowbird_items(markup))
    assert len(r) == 175 and {x["group"] for x in r} == {"Gad Valley", "Mineral Basin", "Peruvian Gulch"}
    assert all(x["status"] == "closed" for x in r) and not any(x["groomed"] for x in r)
    # an open, groomed run (status icon green, a grooming icon)
    row = ('<tr><td class="name">Big Emma</td><td class="status"><div class="icon open"><svg><path fill="#7ED321"></path></svg></div></td>'
           '<td class="difficulty"><div class="icon difficulty-level-green"></div></td><td class="groomed"><div class="icon"></div></td><td class="notes"></td></tr>')
    one = runs.parse_snowbird(lifts.snowbird_items('<span class="panel-label">Gad Valley</span>' + row))
    assert one == [{"name": "Big Emma", "status": "open", "group": "Gad Valley", "kind": "run", "difficulty": "Easiest", "groomed": True}]
    live = row.replace('icon open"', 'icon opening"').replace("7ED321", "8BC53F")      # the live page's open icon
    assert runs.parse_snowbird(lifts.snowbird_items(live))[0]["status"] == "open"


def test_alta_open_lifts():
    from pathlib import Path
    from skicrowd import lifts
    txt = (Path(__file__).parent / "fixtures" / "lifts_alta_open.txt").read_text()
    got = {x.lift: x.status for x in lifts.parse("alta", txt)}
    # once open, rows read "<LIFT> / Closes daily / @ 04:30 pm / Open"
    assert got == {"Sunnyside": "open", "Supreme": "open", "Sugarloaf": "open", "Collins": "open", "Wildcat": "open"}
