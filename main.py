
import os
import reimport os
import re
import json
import pickle
import sqlite3
import threading
from datetime import datetime
from collections import defaultdict
import numpy as np
import pandas as pd
import requests
from sklearn.ensemble import GradientBoostingRegressor
from flask import Flask, request, render_template_string, jsonify

try:
    import urllib3
    urllib3.disable_warnings()
except Exception:
    pass

MIN_ODDS, MAX_ODDS = 2.0, 70.0
HIGH_ODDS_MIN = 15.0
MAX_KELLY_CAP, TOCARD_ODDS_THRESHOLD, TOCARD_KELLY_CAP = 5.0, 20.0, 2.5
PMU_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Linux; Android 13) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Mobile Safari/537.36",
    "Accept": "application/json, text/plain, */*",
}

STORAGE_DIRS = [os.getcwd(), "/storage/emulated/0", "."]

FEATURE_NAMES = [
    "المسافة",
    "المضمار",
    "السائق",
    "المدرب",
    "الاتساق",
    "المال",
    "توب 5 كوانتي",
    "العمر",
    "السرعة",
    "الكوت والتنقط",
]


def pick_path(fn):
    for d in STORAGE_DIRS:
        if d and os.path.isdir(d) and os.access(d, os.W_OK):
            return os.path.join(d, fn)
    return fn


AI_BRAIN_FILE = pick_path("quantum_turf_ai_brain_4y_v9.pkl")


def s_int(v, d=None):
    if v is None or isinstance(v, bool):
        return d
    try:
        s = str(v).strip()
        if not s or s.lower() in ("nan", "none", "-", "np", "n/a", "null"):
            return d
        return int(float(s.replace(",", ".")))
    except Exception:
        return d


def s_float(v, d=0.0):
    if v is None or isinstance(v, bool):
        return d
    try:
        s = str(v).strip().replace(",", ".")
        if not s or s.lower() in ("nan", "none", "-", "np", "n/a", "null"):
            return d
        f = float(s)
        return d if (np.isnan(f) or np.isinf(f)) else f
    except Exception:
        return d


def s_str(v, d="INCONNU"):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return d
    if isinstance(v, dict):
        v = (
            v.get("libelleCourt")
            or v.get("libelleLong")
            or v.get("nom")
            or v.get("libelle")
            or v.get("name")
            or d
        )
    if isinstance(v, (list, tuple)):
        v = " ".join(
            str(x)
            for x in v
            if x is not None and not (isinstance(x, float) and np.isnan(x))
        )
    s = str(v).strip()
    return (
        d
        if (not s or s.upper() in ("NAN", "NONE", "NULL", "-", "N/A"))
        else s
    )


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def clean_id(s):
    return re.sub(r"[^A-Z0-9]", "", s_str(s, "").upper())


def find_col(cols, keys):
    low = {str(c).lower(): c for c in cols}
    for k in keys:
        if k.lower() in low:
            return low[k.lower()]
    for c in cols:
        lc = str(c).lower()
        if any(k.lower() in lc for k in keys):
            return c
    return None


def parse_rk_seconds(raw):
    if raw is None:
        return 0.0
    if isinstance(raw, (int, float)):
        v = float(raw)
        return (
            v
            if 55.0 <= v <= 120.0
            else (
                v / 10.0
                if 550 <= v <= 1200
                else (
                    v / 100.0
                    if 5500 <= v <= 12000
                    else (v / 1000.0 if 55000 <= v <= 120000 else 0.0)
                )
            )
        )
    s = s_str(raw, "")
    m = re.search(r"(\d)[\s:'](\d{2})[^0-9]+(\d{1,2})", s)
    if m:
        return (
            int(m.group(1)) * 60.0
            + int(m.group(2))
            + int(m.group(3)) / (10.0 if len(m.group(3)) == 1 else 100.0)
        )
    m2 = re.search(r"(\d{2,3})[.,](\d{1,2})", s)
    if m2:
        v = float(f"{m2.group(1)}.{m2.group(2)}")
        if 55.0 <= v <= 120.0:
            return v
    return 0.0


def musique_consistency(musique_str):
    s = s_str(musique_str, "").upper()
    if not s or s == "INCONNU":
        return 0.50
    toks = re.findall(r"(10|[0-9]|D|A|T|R)", re.sub(r"\([^)]*\)", "", s))[:6]
    if not toks:
        return 0.50
    mp = {
        "1": 1.0, "2": 0.75, "3": 0.75, "4": 0.5, "5": 0.5,
        "6": 0.25, "7": 0.25, "8": 0.1, "9": 0.1, "10": 0.1,
    }
    return round(float(np.mean([mp.get(t, 0.0) for t in toks])), 3)


def speed_index(rk_sec, dist_m, raw_spd=0.0):
    if raw_spd > 0.0:
        return round(clamp(raw_spd, 0.0, 100.0), 2)
    if rk_sec > 50.0 and s_float(dist_m, 0.0) > 0.0:
        return round(clamp(((1000.0 / rk_sec) - 10.0) * 18.0, 5.0, 99.0), 2)
    return 50.0


def normalize_record(raw, src="ARCHIVE", idx=0):
    if not isinstance(raw, dict):
        return None
    horse = s_str(
        raw.get("horse_name") or raw.get("nom") or raw.get("cheval") or raw.get("name"),
        "",
    ).upper()
    if not horse or horse == "INCONNU":
        horse = f"CHEVAL_{idx+1}"
    dist_m = s_int(raw.get("distance") or raw.get("distance_m") or raw.get("dist"), 0) or 0
    track = s_str(raw.get("track") or raw.get("hippodrome") or raw.get("terrain") or raw.get("hippo"), "INCONNU").upper()
    jockey = s_str(raw.get("jockey") or raw.get("driver") or raw.get("nomJockey") or raw.get("nomDriver"), "INCONNU").upper()
    trainer = s_str(raw.get("trainer") or raw.get("entraineur") or raw.get("nomEntraineur"), "INCONNU").upper()
    musique = s_str(raw.get("musique") or raw.get("form") or raw.get("consistance"), "").upper()
    cons = s_float(raw.get("consistency"), -1.0)
    if cons < 0.0:
        cons = musique_consistency(musique)
    earn = s_float(raw.get("earnings") or raw.get("gains") or raw.get("allocation") or raw.get("gainsCarriere"), 0.0)
    if earn > 1_000_000_000:
        earn /= 100.0
    age = s_int(raw.get("age") or raw.get("ageCheval"), 0) or 0
    if age < 0 or age > 30:
        age = 0
    rk_sec = s_float(raw.get("km_record"), 0.0)
    if rk_sec <= 0.0:
        for k in ("reductionKilometrique", "recordKm", "bestKm", "kmRecord", "chrono", "rk"):
            rk_sec = parse_rk_seconds(raw.get(k))
            if rk_sec > 0.0:
                break
    spd = speed_index(rk_sec, dist_m, s_float(raw.get("speed_score") or raw.get("speed") or raw.get("vitesse"), 0.0))
    pos = s_int(raw.get("finish_pos") or raw.get("pos") or raw.get("arrivee") or raw.get("ordreArrivee"), None)
    q5 = s_int(raw.get("top5_quinte") or raw.get("is_q5"), None)
    if q5 is None:
        q5 = 1 if (pos is not None and 1 <= pos <= 5) else 0
    odds = clamp(s_float(raw.get("odds") or raw.get("cote") or raw.get("rapport"), 10.0), MIN_ODDS, MAX_ODDS)
    if pos == 1:
        target = 1.0
    elif pos in (2, 3):
        target = 0.65
    elif pos in (4, 5):
        target = 0.35
    elif pos is not None and pos > 5:
        target = 0.05
    else:
        te = s_float(raw.get("target_score"), -1.0)
        target = clamp(te, 0.0, 1.0) if te >= 0.0 else clamp(0.75 / odds, 0.02, 0.90)
    return {
        "source": src,
        "race_date": s_str(raw.get("race_date") or raw.get("date") or raw.get("jour"), src),
        "reunion_num": s_int(raw.get("reunion_num") or raw.get("reunion"), 1) or 1,
        "course_num": s_int(raw.get("course_num") or raw.get("course"), (idx % 10) + 1) or 1,
        "num_pmu": s_int(raw.get("num_pmu") or raw.get("numPmu") or raw.get("numero"), idx + 1) or (idx + 1),
        "horse_name": horse,
        "horse_clean": clean_id(horse),
        "distance_m": dist_m,
        "track": track,
        "jockey": jockey,
        "trainer": trainer,
        "musique": musique,
        "consistency": cons,
        "earnings": round(earn, 2),
        "top5_quinte": int(q5),
        "age": age,
        "km_record": round(rk_sec, 2),
        "speed_score": spd,
        "odds": round(odds, 2),
        "finish_pos": pos,
        "target_score": round(target, 4),
    }


def df_to_rows(df, src):
    if df is None or df.empty:
        return []
    cols = list(df.columns)
    m = {
        "horse_name": find_col(cols, ["horse_name", "nom", "cheval", "name"]),
        "num_pmu": find_col(cols, ["num_pmu", "numpmu", "numero", "num"]),
        "race_date": find_col(cols, ["race_date", "date", "jour", "dt"]),
        "distance": find_col(cols, ["distance", "distance_m", "dist", "meters"]),
        "track": find_col(cols, ["track", "hippodrome", "terrain", "hippo", "corde"]),
        "jockey": find_col(cols, ["jockey", "driver", "nomjockey", "nomdriver"]),
        "trainer": find_col(cols, ["trainer", "entraineur", "nomentraineur"]),
        "musique": find_col(cols, ["musique", "form", "consistance"]),
        "consistency": find_col(cols, ["consistency", "atseq", "regularite"]),
        "earnings": find_col(cols, ["earnings", "gains", "allocation", "gains_carriere", "prize"]),
        "top5_quinte": find_col(cols, ["top5_quinte", "is_q5", "quinte", "q5"]),
        "finish_pos": find_col(cols, ["finish_pos", "pos", "arrivee", "classement", "rank"]),
        "age": find_col(cols, ["age", "age_cheval"]),
        "km_record": find_col(cols, ["km_record", "rk", "chrono", "reduction"]),
        "speed_score": find_col(cols, ["speed_score", "speed", "vitesse"]),
        "odds": find_col(cols, ["odds", "cote", "rapport", "dernier_rapport"]),
        "target_score": find_col(cols, ["target_score", "target", "score", "y"]),
    }
    return [
        x
        for x in (
            normalize_record({k: (r.get(c) if c else None) for k, c in m.items()}, src, idx)
            for idx, r in df.iterrows()
        )
        if x
    ]


def flatten_json(obj):
    out = []
    if isinstance(obj, list):
        for it in obj:
            if isinstance(it, dict):
                out.append(it)
            elif isinstance(it, (list, dict)):
                out.extend(flatten_json(it))
    elif isinstance(obj, dict):
        for k in ("participants", "runners", "courses", "races", "data", "items", "records"):
            if isinstance(obj.get(k), list):
                out.extend(flatten_json(obj[k]))
        if not out:
            for v in obj.values():
                if isinstance(v, (list, dict)):
                    out.extend(flatten_json(v))
    return out


def read_all_archives():
    rows, seen = [], set()
    for base in STORAGE_DIRS:
        if not base or not os.path.isdir(base):
            continue
        for root, _, files in os.walk(base):
            if any(b in root for b in ("/proc", "/sys", "/dev", "/data/data", "__pycache__")):
                continue
            for fn in sorted(files):
                fp = os.path.join(root, fn)
                if fp in seen:
                    continue
                seen.add(fp)
                low = fn.lower()
                if "snapshot" in low or "brain" in low:
                    continue
                if low.endswith((".db", ".sqlite", ".sqlite3")):
                    try:
                        conn = sqlite3.connect(f"file:{fp}?mode=ro", uri=True)
                        for (tbl,) in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall():
                            if tbl != "sqlite_sequence":
                                rows.extend(df_to_rows(pd.read_sql_query(f'SELECT * FROM "{tbl}"', conn), f"{fn}:{tbl}"))
                        conn.close()
                    except Exception:
                        pass
                elif low.endswith(".csv"):
                    try:
                        rows.extend(df_to_rows(pd.read_csv(fp, low_memory=False), fn))
                    except Exception:
                        pass
                elif low.endswith(".json"):
                    try:
                        flat = flatten_json(json.load(open(fp, "r", encoding="utf-8", errors="ignore")))
                        rows.extend([x for x in (normalize_record(it, fn, i) for i, it in enumerate(flat)) if x])
                    except Exception:
                        pass
    return rows


def audit_10_features(rows):
    if not rows:
        return {"total": 0, "dist": 0.0, "track": 0.0, "jockey": 0.0, "trainer": 0.0, "cons": 0.0, "earn": 0.0, "q5": 0.0, "age": 0.0, "speed": 0.0, "avg_speed": 50.0, "avg_cons": 0.5, "avg_earn": 1.0}
    n = len(rows)
    pct = lambda pred: round(sum(1 for r in rows if pred(r)) * 100.0 / n, 1)
    speeds = [s_float(r.get("speed_score"), 50.0) for r in rows]
    cons_list = [s_float(r.get("consistency"), 0.5) for r in rows]
    earns = [max(0.0, s_float(r.get("earnings"), 0.0)) for r in rows]
    return {
        "total": n,
        "dist": pct(lambda r: r["distance_m"] > 0),
        "track": pct(lambda r: r["track"] != "INCONNU"),
        "jockey": pct(lambda r: r["jockey"] != "INCONNU"),
        "trainer": pct(lambda r: r["trainer"] != "INCONNU"),
        "cons": pct(lambda r: bool(r["musique"]) or r["consistency"] != 0.5),
        "earn": pct(lambda r: r["earnings"] > 0),
        "q5": pct(lambda r: r["finish_pos"] is not None or r["top5_quinte"] == 1),
        "age": pct(lambda r: r["age"] > 0),
        "speed": pct(lambda r: r["km_record"] > 0 or r["speed_score"] != 50.0),
        "avg_speed": round(float(np.mean(speeds)) if speeds else 50.0, 2),
        "avg_cons": round(float(np.mean(cons_list)) if cons_list else 0.5, 3),
        "avg_earn": round(float(np.mean(earns)) if earns else 1.0, 2),
    }


def feat_v9(r, avg_od, avg_er, max_sp):
    od = clamp(s_float(r.get("odds"), 10.0), MIN_ODDS, MAX_ODDS)
    return [
        clamp(1.0 / od, 0.002, 0.99),
        np.log1p(od),
        clamp(od / max(MIN_ODDS, avg_od), 0.05, 10.0),
        clamp(s_float(r.get("distance_m"), 1800.0) / 2400.0, 0.2, 3.0),
        (abs(hash(s_str(r.get("track"), "INCONNU"))) % 100) / 100.0,
        (abs(hash(s_str(r.get("jockey"), "INCONNU"))) % 100) / 100.0,
        (abs(hash(s_str(r.get("trainer"), "INCONNU"))) % 100) / 100.0,
        clamp(s_float(r.get("consistency"), 0.5), 0.0, 1.0),
        np.log1p(max(0.0, s_float(r.get("earnings"), 0.0))) / max(1.0, np.log1p(max(1.0, avg_er))),
        1.0 if s_int(r.get("top5_quinte"), 0) == 1 else 0.0,
        clamp(s_float(r.get("age"), 5.0), 1.0, 20.0) / 10.0,
        clamp(s_float(r.get("speed_score"), 50.0), 0.0, 100.0) / max(1.0, max_sp),
    ]


def train_brain():
    rows = read_all_archives()
    if not rows:
        rng = np.random.default_rng(42)
        for i in range(400):
            od = float(np.clip(rng.lognormal(1.8, 0.75), MIN_ODDS, MAX_ODDS))
            pos = 1 if rng.random() < clamp(0.85 / od, 0.01, 0.85) else int(rng.integers(2, 13))
            rows.append(normalize_record({"race_date":"2025-01-01","horse_name":f"H_{i+1}","distance":1800,"track":"LONGCHAMP","jockey":f"JK_{(i%10)+1}","trainer":f"TR_{(i%8)+1}","musique":"1p2p3p","earnings":45000.0,"age":4+(i%4),"km_record":71.5,"odds":od,"finish_pos":pos}, "SYNTH", i))
    groups = defaultdict(list)
    for idx, r in enumerate(rows):
        groups[(r["race_date"], r["reunion_num"], r["course_num"])].append((idx, r))
    X = [None] * len(rows)
    y = np.array([clamp(s_float(r.get("target_score"), 0.1), 0.0, 1.0) for r in rows], dtype=float)
    for _, items in groups.items():
        rl = [x[1] for x in items]
        ao = float(np.mean([clamp(s_float(x.get("odds"), 10.0), MIN_ODDS, MAX_ODDS) for x in rl]))
        ae = float(np.mean([max(0.0, s_float(x.get("earnings"), 0.0)) for x in rl])) or 1.0
        ms = float(np.max([max(1.0, s_float(x.get("speed_score"), 50.0)) for x in rl])) or 100.0
        for idx, r in items:
            X[idx] = feat_v9(r, ao, ae, ms)
    model = GradientBoostingRegressor(n_estimators=160, learning_rate=0.05, max_depth=3, random_state=42)
    model.fit(np.array(X, dtype=float), y)
    audit = audit_10_features(rows)
    brain = {"model": model, "trained_at": datetime.utcnow().isoformat(), "samples": len(rows), "audit": audit, "fc": 12}
    pickle.dump(brain, open(AI_BRAIN_FILE, "wb"))
    return brain


def load_brain():
    if os.path.exists(AI_BRAIN_FILE):
        try:
            b = pickle.load(open(AI_BRAIN_FILE, "rb"))
            if isinstance(b, dict) and "model" in b and b.get("fc") == 12 and isinstance(b.get("audit"), dict) and "dist" in b["audit"]:
                return b
        except Exception:
            pass
    return train_brain()


def pmu_date(d):
    s = s_str(d, "")
    if re.match(r"^\d{8}$", s):
        return s
    for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y"):
        try:
            return datetime.strptime(s, fmt).strftime("%d%m%Y")
        except ValueError:
            pass
    return datetime.utcnow().strftime("%d%m%Y")


def fetch_pmu_course_meta(d_pmu, r_num, c_num):
    for base in ("https://online.turfinfo.api.pmu.fr", "https://offline.turfinfo.api.pmu.fr"):
        try:
            resp = requests.get(f"{base}/rest/client/1/programme/{d_pmu}/R{r_num}/C{c_num}", headers=PMU_HEADERS, timeout=7)
            if resp.status_code == 200:
                info = resp.json() if isinstance(resp.json(), dict) else {}
                hippo = info.get("hippodrome")
                track = s_str(hippo, "INCONNU").upper()
                dist = s_int(info.get("distance"), 0) or 0
                return track, dist
        except Exception:
            pass
    return "INCONNU", 0


def fetch_race(date_str, r_num=1, c_num=1):
    d_pmu = pmu_date(date_str)
    meta_track, meta_dist = fetch_pmu_course_meta(d_pmu, r_num, c_num)
    endpoints = [
        f"https://online.turfinfo.api.pmu.fr/rest/client/1/programme/{d_pmu}/R{r_num}/C{c_num}/participants",
        f"https://offline.turfinfo.api.pmu.fr/rest/client/7/programme/{d_pmu}/R{r_num}/C{c_num}/participants",
    ]
    runners = []
    for url in endpoints:
        try:
            resp = requests.get(url, headers=PMU_HEADERS, timeout=8)
            if resp.status_code == 200:
                data = resp.json()
                parts = data.get("participants") if isinstance(data, dict) else data
                if isinstance(parts, list) and parts:
                    for i, p in enumerate(parts):
                        if not isinstance(p, dict):
                            continue
                        c_obj = p.get("dernierRapportDirect") or p.get("rapportDirect") or {}
                        od = c_obj.get("rapport") if isinstance(c_obj, dict) else p.get("cote")
                        runners.append(normalize_record({
                            "race_date": date_str, "reunion_num": r_num, "course_num": c_num,
                            "num_pmu": p.get("numPmu"), "horse_name": p.get("nom"),
                            "distance": p.get("distance") or meta_dist,
                            "track": p.get("hippodrome") or p.get("terrain") or meta_track,
                            "jockey": p.get("driver") or p.get("jockey") or p.get("nomJockey") or p.get("nomDriver"),
                            "trainer": p.get("entraineur") or p.get("nomEntraineur"),
                            "musique": p.get("musique"), "earnings": p.get("gainsCarriere") or p.get("gains"),
                            "age": p.get("age"), "km_record": p.get("reductionKilometrique"),
                            "odds": od, "finish_pos": p.get("ordreArrivee"),
                        }, "PMU_LIVE", i))
                    if runners:
                        return [r for r in runners if r], "PMU_LIVE"
        except Exception:
            pass

    demo_names = [
        "ECLAIR AZUR", "VENT DU NORD", "ETOILE ROYALE", "GALOP DES SABLES", "MIRAGE D'OR",
        "SOLEIL NOIR", "TEMPETE BLEUE", "FLAMME D'ARGENT", "OURAGAN VERT", "ETOILE POLAIRE",
        "COMETE ROUGE", "AUBE DOREE", "RAFALE D'OR", "ECLIPSE BLANCHE", "TONNERRE NOIR",
        "HORIZON CLAIR", "VALSE ROYALE", "FUREUR DES VENTS"
    ]
    jockeys = ["J_RAFFIN", "E_RAFFIN", "B_ROCHARD", "F_NIVARD", "A_ABRIVARD", "M_ABRIVARD", "D_BONNE", "C_LEVESQUE"]
    trainers = ["P_ALLAIRE", "J_BAZIRE", "T_DUVALDESTIN", "S_GUARATO", "L_CL_ABRIVARD", "H_E_BONDO", "A_RIPOLL_RIGO", "N_BAZIRE"]
    musiques = ["1a2a1a", "2a3a1a", "3a4a2a", "5a6a3a", "7a0a4a", "4a2a5a", "6a7a2a", "8a9a5a"]
    for i, nm in enumerate(demo_names):
        od = round(clamp(2.2 + i * 3.95, MIN_ODDS, MAX_ODDS), 2)
        dist = meta_dist if meta_dist > 0 else (2700 if (r_num % 2 == 1) else 2100)
        trk = meta_track if meta_track != "INCONNU" else ("VINCENNES" if (r_num % 2 == 1) else "ENGHIEN")
        runners.append(normalize_record({
            "race_date": date_str, "reunion_num": r_num, "course_num": c_num, "num_pmu": i+1,
            "horse_name": nm, "odds": od, "distance": dist, "track": trk,
            "jockey": jockeys[i % len(jockeys)], "trainer": trainers[i % len(trainers)],
            "musique": musiques[i % len(musiques)], "earnings": 240000 - i * 9500,
            "age": 4 + (i % 6), "km_record": round(70.8 + i * 0.25, 2),
        }, "DEMO_18", i))
    return [r for r in runners if r], "DEMO_18"


def kelly_stake(p, od):
    b = max(0.01, od - 1.0)
    p = clamp(p, 0.001, 0.99)
    rk = ((b * p - (1.0 - p)) / b) * 100.0
    if rk <= 0.0:
        return 0.0
    return round(clamp(rk * 0.25, 0.0, TOCARD_KELLY_CAP if od >= TOCARD_ODDS_THRESHOLD else MAX_KELLY_CAP), 2)


def compute_differentiators(r, ao, ae, ms, ac):
    diffs = []
    od = clamp(s_float(r.get("odds"), 10.0), MIN_ODDS, MAX_ODDS)
    spd = s_float(r.get("speed_score"), 50.0)
    earn = s_float(r.get("earnings"), 0.0)
    cons = s_float(r.get("consistency"), 0.5)
    if spd >= ms - 0.05:
        diffs.append("أعلى سرعة في السباق")
    if cons >= ac - 0.01:
        diffs.append("أعلى اتساق في السباق")
    if earn >= ae and ae > 0:
        diffs.append("رصيد مالي أعلى من المتوسط")
    if od < ao:
        diffs.append(f"كوت أقل من المتوسط ({round(od - ao, 2)})")
    else:
        diffs.append(f"كوت أعلى من المتوسط (+{round(od - ao, 2)})")
    return " | ".join(diffs)


def compute_archive_outperformance(r, audit):
    sp_ratio = s_float(r.get("speed_score"), 50.0) / max(1.0, s_float(audit.get("avg_speed"), 50.0))
    cons_ratio = s_float(r.get("consistency"), 0.5) / max(0.05, s_float(audit.get("avg_cons"), 0.5))
    earn_ratio = (np.log1p(max(0.0, s_float(r.get("earnings"), 0.0))) / max(1.0, np.log1p(max(1.0, s_float(audit.get("avg_earn"), 1.0)))))
    idx_score = (sp_ratio * 0.45 + cons_ratio * 0.35 + earn_ratio * 0.20)
    return round((idx_score - 1.0) * 100.0, 2)


def score_race(runners):
    if not runners:
        return [], {}, [], None, [], []
    b = load_brain()
    audit = b.get("audit") if isinstance(b.get("audit"), dict) and "dist" in b.get("audit", {}) else audit_10_features([])
    ao = float(np.mean([clamp(s_float(x.get("odds"), 10.0), MIN_ODDS, MAX_ODDS) for x in runners]))
    ae = float(np.mean([max(0.0, s_float(x.get("earnings"), 0.0)) for x in runners])) or 1.0
    ms = float(np.max([max(1.0, s_float(x.get("speed_score"), 50.0)) for x in runners])) or 100.0
    ac = float(np.mean([s_float(x.get("consistency"), 0.5) for x in runners]))
    X = np.array([feat_v9(r, ao, ae, ms) for r in runners], dtype=float)
    raw = np.clip(b["model"].predict(X), 0.01, 0.99)
    probs = raw / np.sum(raw)
    out = []
    for r, pw in zip(runners, probs):
        od = clamp(s_float(r.get("odds"), 10.0), MIN_ODDS, MAX_ODDS)
        pw = float(pw)
        edge = (pw - 1.0 / od) * 100.0
        arch_perf = compute_archive_outperformance(r, audit)
        out.append({
            **r,
            "odds": round(od, 2),
            "ai_prob": round(pw * 100.0, 2),
            "fair_odds": round(1.0 / max(0.01, pw), 2),
            "value_edge": round(edge, 2),
            "kelly_pct": kelly_stake(pw, od),
            "archive_outperf_pct": arch_perf,
            "differentiators": compute_differentiators(r, ao, ae, ms, ac),
        })
    out.sort(key=lambda x: x["ai_prob"], reverse=True)
    horse_names_ordered = [f"#{idx+1} {x['horse_name']}" for idx, x in enumerate(out)]
    fav_horse = min(out, key=lambda x: s_float(x.get("odds"), MAX_ODDS)) if out else None
    high_odds_horses = sorted(
        [x for x in out if HIGH_ODDS_MIN <= s_float(x.get("odds"), 0.0) <= MAX_ODDS],
        key=lambda x: (s_float(x.get("value_edge"), -999.0), s_float(x.get("ai_prob"), 0.0)),
        reverse=True,
    )[:6]
    surprises = [x for x in out if (10.0 <= s_float(x.get("odds"), 0.0) <= MAX_ODDS) or s_float(x.get("value_edge"), 0.0) > 2.0][:6]
    return out, audit, horse_names_ordered, fav_horse, surprises, high_odds_horses


app = Flask(__name__)
HTML = """<!doctype html><html lang="ar" dir="rtl"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Quantum Turf V9</title>
<style>body{font-family:Tahoma,Arial,sans-serif;background:#0f172a;color:#e2e8f0;margin:0;padding:12px}.wrap{max-width:960px;margin:auto}.card{background:#1e293b;border-radius:12px;padding:14px;margin-bottom:14px}input,button{padding:7px 10px;border-radius:8px;border:1px solid #475569;background:#0f172a;color:#fff;margin:3px}button{background:#2563eb;border-color:#2563eb;font-weight:bold;cursor:pointer}.sec{background:#059669;border-color:#059669}.hcard{background:#0f172a;border:1px solid #334155;border-radius:10px;padding:12px;margin-bottom:10px}.hname{font-size:15px;font-weight:bold;color:#f8fafc;margin-bottom:4px}.hprob{font-size:12px;color:#93c5fd;border-bottom:1px solid #1e293b;padding-bottom:6px;margin-bottom:8px}.hgrid{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:6px;font-size:12px}.diff{margin-top:8px;padding-top:6px;border-top:1px dashed #334155;font-size:11px;color:#fde68a}.pos{color:#34d399;font-weight:bold}.neg{color:#f87171}.audit{font-size:11px;color:#cbd5e1;line-height:1.75;margin-top:8px;background:#0f172a;padding:8px;border-radius:8px}.srcbadge{display:inline-block;padding:2px 8px;border-radius:6px;font-size:11px;font-weight:bold;background:#1d4ed8;color:#fff;margin-bottom:6px}.top6box{background:#0f172a;border:1px solid #2563eb;border-radius:10px;padding:10px;margin-top:8px}.top6row{padding:6px 4px;border-bottom:1px solid #1e293b;font-size:12px;display:flex;justify-content:space-between;flex-wrap:wrap;gap:6px}.top6row:last-child{border-bottom:none}.favbox{background:#0f172a;border:1px solid #059669;border-radius:10px;padding:10px;margin-bottom:10px;font-size:12px}.surpbox{background:#0f172a;border:1px solid #d97706;border-radius:10px;padding:10px;font-size:12px;margin-bottom:10px}</style></head>
<body><div class="wrap"><div class="card"><h3>🏇 Quantum Turf Omni-Engine V9 — سيرفر PMU</h3>
<div class="srcbadge">مصدر السباق: {{src_mode}} | الكوتة: 2 → 70</div>
<form method="get" action="/"><input type="date" name="date" value="{{d}}"> R:<input type="number" name="r" value="{{r}}" min="1" max="20" style="width:60px"> C:<input type="number" name="c" value="{{c}}" min="1" max="20" style="width:60px">
<button type="submit">تحليل</button><button type="submit" formaction="/retrain" formmethod="post" class="sec">امتحان وتدريب الأرشيف</button></form>
{% if msg %}<p style="color:#34d399;font-size:12px">{{msg}}</p>{% endif %}
{% if audit and audit.total %}<div class="audit"><b>📊 امتحان الأرشيف ({{audit.total}} سجل) — المناهج: {{fn_list|join("، ")}}:</b><br>
المسافة: <b>{{audit.dist}}%</b> | المضمار: <b>{{audit.track}}%</b> | السائق: <b>{{audit.jockey}}%</b> | المدرب: <b>{{audit.trainer}}%</b> | الاتساق: <b>{{audit.cons}}%</b> | المال: <b>{{audit.earn}}%</b> | توب 5 كوانتي: <b>{{audit.q5}}%</b> | العمر: <b>{{audit.age}}%</b> | السرعة: <b>{{audit.speed}}%</b></div>{% endif %}
{% if h_names %}<div class="audit"><b>🐴 ترتيب الخيول في التنقط (من الأول حتى الأخير):</b><br>{{h_names|join(" ← ")}}</div>{% endif %}</div>
<div class="card"><h3>📋 تفاصيل الخيول، المناهج، التنقط، والمتمايزات ({{runners|length}})</h3>
{% for x in runners %}<div class="hcard">
<div class="hname">#{{loop.index}} — {{x.horse_name}} (رقم {{x.num_pmu}})</div>
<div class="hprob">التنقط (فوز AI): <span class="pos">{{x.ai_prob}}%</span> | عادل: <b>{{x.fair_odds}}</b> | هامش: <span class="{{'pos' if x.value_edge>0 else 'neg'}}">{{x.value_edge}}%</span> | Kelly: <b>{{x.kelly_pct}}%</b> | تفوق الأرشيف: <span class="{{'pos' if x.archive_outperf_pct>=0 else 'neg'}}">{{x.archive_outperf_pct}}%</span></div>
<div class="hgrid">
<div>الكوت والتنقط: <b>{{x.odds}}</b> ({{x.ai_prob}}%)</div>
<div>المسافة: <b>{{x.distance_m}}m</b></div>
<div>المضمار: <b>{{x.track}}</b></div>
<div>السائق: <b>{{x.jockey}}</b></div>
<div>المدرب: <b>{{x.trainer}}</b></div>
<div>الاتساق: <b>{{x.consistency}}</b> ({{x.musique or '-'}})</div>
<div>المال: <b>{{x.earnings}}</b></div>
<div>توب 5 كوانتي: <b>{{x.top5_quinte}}</b></div>
<div>العمر: <b>{{x.age}}</b></div>
<div>السرعة: <b>{{x.speed_score}}</b> (RK: {{x.km_record}})</div>
</div>
<div class="diff"><b>⚡ المتمايزات:</b> {{x.differentiators}}</div>
</div>{% endfor %}</div>
<div class="card"><h3>🏆 TOP 6 توقعات</h3><div class="top6box">
{% for x in top6 %}<div class="top6row">
<div><b>#{{loop.index}} — {{x.horse_name}}</b> (رقم {{x.num_pmu}})</div>
<div>فوز AI: <span class="pos">{{x.ai_prob}}%</span> | كوت: <b>{{x.odds}}</b> | عادل: <b>{{x.fair_odds}}</b> | هامش: <span class="{{'pos' if x.value_edge>0 else 'neg'}}">{{x.value_edge}}%</span></div>
</div>{% endfor %}
</div></div>
<div class="card"><h3>⭐ كوتة فافوري وخيول المفاجأة (ملح الكانتي)</h3>
{% if fav_horse %}<div class="favbox"><b>🎯 كوتة فافوري:</b> <b>{{fav_horse.horse_name}}</b> (رقم {{fav_horse.num_pmu}}) — الكوت: <span class="pos">{{fav_horse.odds}}</span> | فوز AI: <b>{{fav_horse.ai_prob}}%</b> | عادل: <b>{{fav_horse.fair_odds}}</b></div>{% endif %}
<div class="surpbox"><b>🚀 خيول كوتة مرتفعة (15 → 70):</b><br>
{% for h in high_odds_horses %}<div class="top6row"><div><b>{{h.horse_name}}</b> (رقم {{h.num_pmu}})</div><div>الكوت: <b>{{h.odds}}</b> | فوز AI: <span class="pos">{{h.ai_prob}}%</span> | هامش: <span class="{{'pos' if h.value_edge>0 else 'neg'}}">{{h.value_edge}}%</span></div></div>{% else %}<div>لا توجد خيول بكوت مرتفع ضمن هذا النطاق حالياً.</div>{% endfor %}
</div>
<div class="surpbox"><b>⚡ خيول المفاجأة (ملح الكانتي):</b><br>
{% for s in surprises %}<div class="top6row"><div><b>{{s.horse_name}}</b> (رقم {{s.num_pmu}})</div><div>الكوت: <b>{{s.odds}}</b> | فوز AI: <span class="pos">{{s.ai_prob}}%</span> | هامش: <span class="{{'pos' if s.value_edge>0 else 'neg'}}">{{s.value_edge}}%</span></div></div>{% else %}<div>لا توجد خيول مفاجأة بارزة في هذا السباق.</div>{% endfor %}
</div></div></div></body></html>"""


@app.route("/")
def index():
    d, r, c = s_str(request.args.get("date"), datetime.utcnow().strftime("%Y-%m-%d")), s_int(request.args.get("r"), 1) or 1, s_int(request.args.get("c"), 1) or 1
    raw_runners, src_mode = fetch_race(d, r, c)
    runners, audit, h_names, fav_horse, surprises, high_odds_horses = score_race(raw_runners)
    return render_template_string(HTML, d=d, r=r, c=c, runners=runners, top6=runners[:6], fav_horse=fav_horse, surprises=surprises, high_odds_horses=high_odds_horses, audit=audit, h_names=h_names, fn_list=FEATURE_NAMES, src_mode=src_mode, msg=s_str(request.args.get("msg"), ""))


@app.route("/retrain", methods=["POST"])
def retrain():
    b = train_brain()
    msg = f"تم امتحان وتدريب الأرشيف على {b['samples']} سجل ({b['trained_at']})"
    return f'<script>window.location.href="/?msg={requests.utils.quote(msg)}";</script>'


@app.route("/api/predict")
def api_predict():
    d, r, c = s_str(request.args.get("date"), datetime.utcnow().strftime("%Y-%m-%d")), s_int(request.args.get("r"), 1) or 1, s_int(request.args.get("c"), 1) or 1
    raw_runners, src_mode = fetch_race(d, r, c)
    runners, audit, h_names, fav_horse, surprises, high_odds_horses = score_race(raw_runners)
    return jsonify({"date": d, "r": r, "c": c, "odds_range": [MIN_ODDS, MAX_ODDS], "source": src_mode, "audit": audit, "horse_order": h_names, "features": FEATURE_NAMES, "top6": runners[:6], "fav_horse": fav_horse, "high_odds_horses": high_odds_horses, "surprises": surprises, "runners": runners})


def run_flask(port):
    load_brain()
    app.run(host="127.0.0.1", port=port, debug=False, use_reloader=False)


def open_webview_if_android(url):
    try:
        from jnius import autoclass
        PythonActivity = autoclass("org.kivy.android.PythonActivity")
        Intent = autoclass("android.content.Intent")
        Uri = autoclass("android.net.Uri")
        intent = Intent(Intent.ACTION_VIEW, Uri.parse(url))
        PythonActivity.mActivity.startActivity(intent)
        return True
    except Exception:
        return False


if __name__ == "__main__":
    port = s_int(os.environ.get("PORT"), 5000) or 5000
    t = threading.Thread(target=run_flask, args=(port,), daemon=True)
    t.start()
    url = f"http://127.0.0.1:{port}"
    print(f"🚀 {url}")
    if not open_webview_if_android(url):
        run_flask(port) if not t.is_alive() else t.join()

import json
import pickle
import sqlite3
import threading
from datetime import datetime
from collections import defaultdict
import numpy as np
import pandas as pd
import requests
from sklearn.ensemble import GradientBoostingRegressor
from flask import Flask, request, render_template_string, jsonify

try:
    import urllib3
    urllib3.disable_warnings()
except Exception:
    pass

MIN_ODDS, MAX_ODDS = 2.0, 70.0
HIGH_ODDS_MIN = 15.0
MAX_KELLY_CAP, TOCARD_ODDS_THRESHOLD, TOCARD_KELLY_CAP = 5.0, 20.0, 2.5
PMU_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Linux; Android 13) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Mobile Safari/537.36",
    "Accept": "application/json, text/plain, */*",
}

STORAGE_DIRS = [os.getcwd(), "/storage/emulated/0", "."]

FEATURE_NAMES = [
    "المسافة",
    "المضمار",
    "السائق",
    "المدرب",
    "الاتساق",
    "المال",
    "توب 5 كوانتي",
    "العمر",
    "السرعة",
    "الكوت والتنقط",
]


def pick_path(fn):
    for d in STORAGE_DIRS:
        if d and os.path.isdir(d) and os.access(d, os.W_OK):
            return os.path.join(d, fn)
    return fn


AI_BRAIN_FILE = pick_path("quantum_turf_ai_brain_4y_v9.pkl")


def s_int(v, d=None):
    if v is None or isinstance(v, bool):
        return d
    try:
        s = str(v).strip()
        if not s or s.lower() in ("nan", "none", "-", "np", "n/a", "null"):
            return d
        return int(float(s.replace(",", ".")))
    except Exception:
        return d


def s_float(v, d=0.0):
    if v is None or isinstance(v, bool):
        return d
    try:
        s = str(v).strip().replace(",", ".")
        if not s or s.lower() in ("nan", "none", "-", "np", "n/a", "null"):
            return d
        f = float(s)
        return d if (np.isnan(f) or np.isinf(f)) else f
    except Exception:
        return d


def s_str(v, d="INCONNU"):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return d
    if isinstance(v, dict):
        v = (
            v.get("libelleCourt")
            or v.get("libelleLong")
            or v.get("nom")
            or v.get("libelle")
            or v.get("name")
            or d
        )
    if isinstance(v, (list, tuple)):
        v = " ".join(
            str(x)
            for x in v
            if x is not None and not (isinstance(x, float) and np.isnan(x))
        )
    s = str(v).strip()
    return (
        d
        if (not s or s.upper() in ("NAN", "NONE", "NULL", "-", "N/A"))
        else s
    )


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def clean_id(s):
    return re.sub(r"[^A-Z0-9]", "", s_str(s, "").upper())


def find_col(cols, keys):
    low = {str(c).lower(): c for c in cols}
    for k in keys:
        if k.lower() in low:
            return low[k.lower()]
    for c in cols:
        lc = str(c).lower()
        if any(k.lower() in lc for k in keys):
            return c
    return None


def parse_rk_seconds(raw):
    if raw is None:
        return 0.0
    if isinstance(raw, (int, float)):
        v = float(raw)
        return (
            v
            if 55.0 <= v <= 120.0
            else (
                v / 10.0
                if 550 <= v <= 1200
                else (
                    v / 100.0
                    if 5500 <= v <= 12000
                    else (v / 1000.0 if 55000 <= v <= 120000 else 0.0)
                )
            )
        )
    s = s_str(raw, "")
    m = re.search(r"(\d)[\s:'](\d{2})[^0-9]+(\d{1,2})", s)
    if m:
        return (
            int(m.group(1)) * 60.0
            + int(m.group(2))
            + int(m.group(3)) / (10.0 if len(m.group(3)) == 1 else 100.0)
        )
    m2 = re.search(r"(\d{2,3})[.,](\d{1,2})", s)
    if m2:
        v = float(f"{m2.group(1)}.{m2.group(2)}")
        if 55.0 <= v <= 120.0:
            return v
    return 0.0


def musique_consistency(musique_str):
    s = s_str(musique_str, "").upper()
    if not s or s == "INCONNU":
        return 0.50
    toks = re.findall(r"(10|[0-9]|D|A|T|R)", re.sub(r"\([^)]*\)", "", s))[:6]
    if not toks:
        return 0.50
    mp = {
        "1": 1.0, "2": 0.75, "3": 0.75, "4": 0.5, "5": 0.5,
        "6": 0.25, "7": 0.25, "8": 0.1, "9": 0.1, "10": 0.1,
    }
    return round(float(np.mean([mp.get(t, 0.0) for t in toks])), 3)


def speed_index(rk_sec, dist_m, raw_spd=0.0):
    if raw_spd > 0.0:
        return round(clamp(raw_spd, 0.0, 100.0), 2)
    if rk_sec > 50.0 and s_float(dist_m, 0.0) > 0.0:
        return round(clamp(((1000.0 / rk_sec) - 10.0) * 18.0, 5.0, 99.0), 2)
    return 50.0


def normalize_record(raw, src="ARCHIVE", idx=0):
    if not isinstance(raw, dict):
        return None
    horse = s_str(
        raw.get("horse_name") or raw.get("nom") or raw.get("cheval") or raw.get("name"),
        "",
    ).upper()
    if not horse or horse == "INCONNU":
        horse = f"CHEVAL_{idx+1}"
    dist_m = s_int(raw.get("distance") or raw.get("distance_m") or raw.get("dist"), 0) or 0
    track = s_str(raw.get("track") or raw.get("hippodrome") or raw.get("terrain") or raw.get("hippo"), "INCONNU").upper()
    jockey = s_str(raw.get("jockey") or raw.get("driver") or raw.get("nomJockey") or raw.get("nomDriver"), "INCONNU").upper()
    trainer = s_str(raw.get("trainer") or raw.get("entraineur") or raw.get("nomEntraineur"), "INCONNU").upper()
    musique = s_str(raw.get("musique") or raw.get("form") or raw.get("consistance"), "").upper()
    cons = s_float(raw.get("consistency"), -1.0)
    if cons < 0.0:
        cons = musique_consistency(musique)
    earn = s_float(raw.get("earnings") or raw.get("gains") or raw.get("allocation") or raw.get("gainsCarriere"), 0.0)
    if earn > 1_000_000_000:
        earn /= 100.0
    age = s_int(raw.get("age") or raw.get("ageCheval"), 0) or 0
    if age < 0 or age > 30:
        age = 0
    rk_sec = s_float(raw.get("km_record"), 0.0)
    if rk_sec <= 0.0:
        for k in ("reductionKilometrique", "recordKm", "bestKm", "kmRecord", "chrono", "rk"):
            rk_sec = parse_rk_seconds(raw.get(k))
            if rk_sec > 0.0:
                break
    spd = speed_index(rk_sec, dist_m, s_float(raw.get("speed_score") or raw.get("speed") or raw.get("vitesse"), 0.0))
    pos = s_int(raw.get("finish_pos") or raw.get("pos") or raw.get("arrivee") or raw.get("ordreArrivee"), None)
    q5 = s_int(raw.get("top5_quinte") or raw.get("is_q5"), None)
    if q5 is None:
        q5 = 1 if (pos is not None and 1 <= pos <= 5) else 0
    odds = clamp(s_float(raw.get("odds") or raw.get("cote") or raw.get("rapport"), 10.0), MIN_ODDS, MAX_ODDS)
    if pos == 1:
        target = 1.0
    elif pos in (2, 3):
        target = 0.65
    elif pos in (4, 5):
        target = 0.35
    elif pos is not None and pos > 5:
        target = 0.05
    else:
        te = s_float(raw.get("target_score"), -1.0)
        target = clamp(te, 0.0, 1.0) if te >= 0.0 else clamp(0.75 / odds, 0.02, 0.90)
    return {
        "source": src,
        "race_date": s_str(raw.get("race_date") or raw.get("date") or raw.get("jour"), src),
        "reunion_num": s_int(raw.get("reunion_num") or raw.get("reunion"), 1) or 1,
        "course_num": s_int(raw.get("course_num") or raw.get("course"), (idx % 10) + 1) or 1,
        "num_pmu": s_int(raw.get("num_pmu") or raw.get("numPmu") or raw.get("numero"), idx + 1) or (idx + 1),
        "horse_name": horse,
        "horse_clean": clean_id(horse),
        "distance_m": dist_m,
        "track": track,
        "jockey": jockey,
        "trainer": trainer,
        "musique": musique,
        "consistency": cons,
        "earnings": round(earn, 2),
        "top5_quinte": int(q5),
        "age": age,
        "km_record": round(rk_sec, 2),
        "speed_score": spd,
        "odds": round(odds, 2),
        "finish_pos": pos,
        "target_score": round(target, 4),
    }


def df_to_rows(df, src):
    if df is None or df.empty:
        return []
    cols = list(df.columns)
    m = {
        "horse_name": find_col(cols, ["horse_name", "nom", "cheval", "name"]),
        "num_pmu": find_col(cols, ["num_pmu", "numpmu", "numero", "num"]),
        "race_date": find_col(cols, ["race_date", "date", "jour", "dt"]),
        "distance": find_col(cols, ["distance", "distance_m", "dist", "meters"]),
        "track": find_col(cols, ["track", "hippodrome", "terrain", "hippo", "corde"]),
        "jockey": find_col(cols, ["jockey", "driver", "nomjockey", "nomdriver"]),
        "trainer": find_col(cols, ["trainer", "entraineur", "nomentraineur"]),
        "musique": find_col(cols, ["musique", "form", "consistance"]),
        "consistency": find_col(cols, ["consistency", "atseq", "regularite"]),
        "earnings": find_col(cols, ["earnings", "gains", "allocation", "gains_carriere", "prize"]),
        "top5_quinte": find_col(cols, ["top5_quinte", "is_q5", "quinte", "q5"]),
        "finish_pos": find_col(cols, ["finish_pos", "pos", "arrivee", "classement", "rank"]),
        "age": find_col(cols, ["age", "age_cheval"]),
        "km_record": find_col(cols, ["km_record", "rk", "chrono", "reduction"]),
        "speed_score": find_col(cols, ["speed_score", "speed", "vitesse"]),
        "odds": find_col(cols, ["odds", "cote", "rapport", "dernier_rapport"]),
        "target_score": find_col(cols, ["target_score", "target", "score", "y"]),
    }
    return [
        x
        for x in (
            normalize_record({k: (r.get(c) if c else None) for k, c in m.items()}, src, idx)
            for idx, r in df.iterrows()
        )
        if x
    ]


def flatten_json(obj):
    out = []
    if isinstance(obj, list):
        for it in obj:
            if isinstance(it, dict):
                out.append(it)
            elif isinstance(it, (list, dict)):
                out.extend(flatten_json(it))
    elif isinstance(obj, dict):
        for k in ("participants", "runners", "courses", "races", "data", "items", "records"):
            if isinstance(obj.get(k), list):
                out.extend(flatten_json(obj[k]))
        if not out:
            for v in obj.values():
                if isinstance(v, (list, dict)):
                    out.extend(flatten_json(v))
    return out


def read_all_archives():
    rows, seen = [], set()
    for base in STORAGE_DIRS:
        if not base or not os.path.isdir(base):
            continue
        for root, _, files in os.walk(base):
            if any(b in root for b in ("/proc", "/sys", "/dev", "/data/data", "__pycache__")):
                continue
            for fn in sorted(files):
                fp = os.path.join(root, fn)
                if fp in seen:
                    continue
                seen.add(fp)
                low = fn.lower()
                if "snapshot" in low or "brain" in low:
                    continue
                if low.endswith((".db", ".sqlite", ".sqlite3")):
                    try:
                        conn = sqlite3.connect(f"file:{fp}?mode=ro", uri=True)
                        for (tbl,) in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall():
                            if tbl != "sqlite_sequence":
                                rows.extend(df_to_rows(pd.read_sql_query(f'SELECT * FROM "{tbl}"', conn), f"{fn}:{tbl}"))
                        conn.close()
                    except Exception:
                        pass
                elif low.endswith(".csv"):
                    try:
                        rows.extend(df_to_rows(pd.read_csv(fp, low_memory=False), fn))
                    except Exception:
                        pass
                elif low.endswith(".json"):
                    try:
                        flat = flatten_json(json.load(open(fp, "r", encoding="utf-8", errors="ignore")))
                        rows.extend([x for x in (normalize_record(it, fn, i) for i, it in enumerate(flat)) if x])
                    except Exception:
                        pass
    return rows


def audit_10_features(rows):
    if not rows:
        return {"total": 0, "dist": 0.0, "track": 0.0, "jockey": 0.0, "trainer": 0.0, "cons": 0.0, "earn": 0.0, "q5": 0.0, "age": 0.0, "speed": 0.0, "avg_speed": 50.0, "avg_cons": 0.5, "avg_earn": 1.0}
    n = len(rows)
    pct = lambda pred: round(sum(1 for r in rows if pred(r)) * 100.0 / n, 1)
    speeds = [s_float(r.get("speed_score"), 50.0) for r in rows]
    cons_list = [s_float(r.get("consistency"), 0.5) for r in rows]
    earns = [max(0.0, s_float(r.get("earnings"), 0.0)) for r in rows]
    return {
        "total": n,
        "dist": pct(lambda r: r["distance_m"] > 0),
        "track": pct(lambda r: r["track"] != "INCONNU"),
        "jockey": pct(lambda r: r["jockey"] != "INCONNU"),
        "trainer": pct(lambda r: r["trainer"] != "INCONNU"),
        "cons": pct(lambda r: bool(r["musique"]) or r["consistency"] != 0.5),
        "earn": pct(lambda r: r["earnings"] > 0),
        "q5": pct(lambda r: r["finish_pos"] is not None or r["top5_quinte"] == 1),
        "age": pct(lambda r: r["age"] > 0),
        "speed": pct(lambda r: r["km_record"] > 0 or r["speed_score"] != 50.0),
        "avg_speed": round(float(np.mean(speeds)) if speeds else 50.0, 2),
        "avg_cons": round(float(np.mean(cons_list)) if cons_list else 0.5, 3),
        "avg_earn": round(float(np.mean(earns)) if earns else 1.0, 2),
    }


def feat_v9(r, avg_od, avg_er, max_sp):
    od = clamp(s_float(r.get("odds"), 10.0), MIN_ODDS, MAX_ODDS)
    return [
        clamp(1.0 / od, 0.002, 0.99),
        np.log1p(od),
        clamp(od / max(MIN_ODDS, avg_od), 0.05, 10.0),
        clamp(s_float(r.get("distance_m"), 1800.0) / 2400.0, 0.2, 3.0),
        (abs(hash(s_str(r.get("track"), "INCONNU"))) % 100) / 100.0,
        (abs(hash(s_str(r.get("jockey"), "INCONNU"))) % 100) / 100.0,
        (abs(hash(s_str(r.get("trainer"), "INCONNU"))) % 100) / 100.0,
        clamp(s_float(r.get("consistency"), 0.5), 0.0, 1.0),
        np.log1p(max(0.0, s_float(r.get("earnings"), 0.0))) / max(1.0, np.log1p(max(1.0, avg_er))),
        1.0 if s_int(r.get("top5_quinte"), 0) == 1 else 0.0,
        clamp(s_float(r.get("age"), 5.0), 1.0, 20.0) / 10.0,
        clamp(s_float(r.get("speed_score"), 50.0), 0.0, 100.0) / max(1.0, max_sp),
    ]


def train_brain():
    rows = read_all_archives()
    if not rows:
        rng = np.random.default_rng(42)
        for i in range(400):
            od = float(np.clip(rng.lognormal(1.8, 0.75), MIN_ODDS, MAX_ODDS))
            pos = 1 if rng.random() < clamp(0.85 / od, 0.01, 0.85) else int(rng.integers(2, 13))
            rows.append(normalize_record({"race_date":"2025-01-01","horse_name":f"H_{i+1}","distance":1800,"track":"LONGCHAMP","jockey":f"JK_{(i%10)+1}","trainer":f"TR_{(i%8)+1}","musique":"1p2p3p","earnings":45000.0,"age":4+(i%4),"km_record":71.5,"odds":od,"finish_pos":pos}, "SYNTH", i))
    groups = defaultdict(list)
    for idx, r in enumerate(rows):
        groups[(r["race_date"], r["reunion_num"], r["course_num"])].append((idx, r))
    X = [None] * len(rows)
    y = np.array([clamp(s_float(r.get("target_score"), 0.1), 0.0, 1.0) for r in rows], dtype=float)
    for _, items in groups.items():
        rl = [x[1] for x in items]
        ao = float(np.mean([clamp(s_float(x.get("odds"), 10.0), MIN_ODDS, MAX_ODDS) for x in rl]))
        ae = float(np.mean([max(0.0, s_float(x.get("earnings"), 0.0)) for x in rl])) or 1.0
        ms = float(np.max([max(1.0, s_float(x.get("speed_score"), 50.0)) for x in rl])) or 100.0
        for idx, r in items:
            X[idx] = feat_v9(r, ao, ae, ms)
    model = GradientBoostingRegressor(n_estimators=160, learning_rate=0.05, max_depth=3, random_state=42)
    model.fit(np.array(X, dtype=float), y)
    audit = audit_10_features(rows)
    brain = {"model": model, "trained_at": datetime.utcnow().isoformat(), "samples": len(rows), "audit": audit, "fc": 12}
    pickle.dump(brain, open(AI_BRAIN_FILE, "wb"))
    return brain


def load_brain():
    if os.path.exists(AI_BRAIN_FILE):
        try:
            b = pickle.load(open(AI_BRAIN_FILE, "rb"))
            if isinstance(b, dict) and "model" in b and b.get("fc") == 12 and isinstance(b.get("audit"), dict) and "dist" in b["audit"]:
                return b
        except Exception:
            pass
    return train_brain()


def pmu_date(d):
    s = s_str(d, "")
    if re.match(r"^\d{8}$", s):
        return s
    for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y"):
        try:
            return datetime.strptime(s, fmt).strftime("%d%m%Y")
        except ValueError:
            pass
    return datetime.utcnow().strftime("%d%m%Y")


def fetch_pmu_course_meta(d_pmu, r_num, c_num):
    for base in ("https://online.turfinfo.api.pmu.fr", "https://offline.turfinfo.api.pmu.fr"):
        try:
            resp = requests.get(f"{base}/rest/client/1/programme/{d_pmu}/R{r_num}/C{c_num}", headers=PMU_HEADERS, timeout=7)
            if resp.status_code == 200:
                info = resp.json() if isinstance(resp.json(), dict) else {}
                hippo = info.get("hippodrome")
                track = s_str(hippo, "INCONNU").upper()
                dist = s_int(info.get("distance"), 0) or 0
                return track, dist
        except Exception:
            pass
    return "INCONNU", 0


def fetch_race(date_str, r_num=1, c_num=1):
    d_pmu = pmu_date(date_str)
    meta_track, meta_dist = fetch_pmu_course_meta(d_pmu, r_num, c_num)
    endpoints = [
        f"https://online.turfinfo.api.pmu.fr/rest/client/1/programme/{d_pmu}/R{r_num}/C{c_num}/participants",
        f"https://offline.turfinfo.api.pmu.fr/rest/client/7/programme/{d_pmu}/R{r_num}/C{c_num}/participants",
    ]
    runners = []
    for url in endpoints:
        try:
            resp = requests.get(url, headers=PMU_HEADERS, timeout=8)
            if resp.status_code == 200:
                data = resp.json()
                parts = data.get("participants") if isinstance(data, dict) else data
                if isinstance(parts, list) and parts:
                    for i, p in enumerate(parts):
                        if not isinstance(p, dict):
                            continue
                        c_obj = p.get("dernierRapportDirect") or p.get("rapportDirect") or {}
                        od = c_obj.get("rapport") if isinstance(c_obj, dict) else p.get("cote")
                        runners.append(normalize_record({
                            "race_date": date_str, "reunion_num": r_num, "course_num": c_num,
                            "num_pmu": p.get("numPmu"), "horse_name": p.get("nom"),
                            "distance": p.get("distance") or meta_dist,
                            "track": p.get("hippodrome") or p.get("terrain") or meta_track,
                            "jockey": p.get("driver") or p.get("jockey") or p.get("nomJockey") or p.get("nomDriver"),
                            "trainer": p.get("entraineur") or p.get("nomEntraineur"),
                            "musique": p.get("musique"), "earnings": p.get("gainsCarriere") or p.get("gains"),
                            "age": p.get("age"), "km_record": p.get("reductionKilometrique"),
                            "odds": od, "finish_pos": p.get("ordreArrivee"),
                        }, "PMU_LIVE", i))
                    if runners:
                        return [r for r in runners if r], "PMU_LIVE"
        except Exception:
            pass

    demo_names = [
        "ECLAIR AZUR", "VENT DU NORD", "ETOILE ROYALE", "GALOP DES SABLES", "MIRAGE D'OR",
        "SOLEIL NOIR", "TEMPETE BLEUE", "FLAMME D'ARGENT", "OURAGAN VERT", "ETOILE POLAIRE",
        "COMETE ROUGE", "AUBE DOREE", "RAFALE D'OR", "ECLIPSE BLANCHE", "TONNERRE NOIR",
        "HORIZON CLAIR", "VALSE ROYALE", "FUREUR DES VENTS"
    ]
    jockeys = ["J_RAFFIN", "E_RAFFIN", "B_ROCHARD", "F_NIVARD", "A_ABRIVARD", "M_ABRIVARD", "D_BONNE", "C_LEVESQUE"]
    trainers = ["P_ALLAIRE", "J_BAZIRE", "T_DUVALDESTIN", "S_GUARATO", "L_CL_ABRIVARD", "H_E_BONDO", "A_RIPOLL_RIGO", "N_BAZIRE"]
    musiques = ["1a2a1a", "2a3a1a", "3a4a2a", "5a6a3a", "7a0a4a", "4a2a5a", "6a7a2a", "8a9a5a"]
    for i, nm in enumerate(demo_names):
        od = round(clamp(2.2 + i * 3.95, MIN_ODDS, MAX_ODDS), 2)
        dist = meta_dist if meta_dist > 0 else (2700 if (r_num % 2 == 1) else 2100)
        trk = meta_track if meta_track != "INCONNU" else ("VINCENNES" if (r_num % 2 == 1) else "ENGHIEN")
        runners.append(normalize_record({
            "race_date": date_str, "reunion_num": r_num, "course_num": c_num, "num_pmu": i+1,
            "horse_name": nm, "odds": od, "distance": dist, "track": trk,
            "jockey": jockeys[i % len(jockeys)], "trainer": trainers[i % len(trainers)],
            "musique": musiques[i % len(musiques)], "earnings": 240000 - i * 9500,
            "age": 4 + (i % 6), "km_record": round(70.8 + i * 0.25, 2),
        }, "DEMO_18", i))
    return [r for r in runners if r], "DEMO_18"


def kelly_stake(p, od):
    b = max(0.01, od - 1.0)
    p = clamp(p, 0.001, 0.99)
    rk = ((b * p - (1.0 - p)) / b) * 100.0
    if rk <= 0.0:
        return 0.0
    return round(clamp(rk * 0.25, 0.0, TOCARD_KELLY_CAP if od >= TOCARD_ODDS_THRESHOLD else MAX_KELLY_CAP), 2)


def compute_differentiators(r, ao, ae, ms, ac):
    diffs = []
    od = clamp(s_float(r.get("odds"), 10.0), MIN_ODDS, MAX_ODDS)
    spd = s_float(r.get("speed_score"), 50.0)
    earn = s_float(r.get("earnings"), 0.0)
    cons = s_float(r.get("consistency"), 0.5)
    if spd >= ms - 0.05:
        diffs.append("أعلى سرعة في السباق")
    if cons >= ac - 0.01:
        diffs.append("أعلى اتساق في السباق")
    if earn >= ae and ae > 0:
        diffs.append("رصيد مالي أعلى من المتوسط")
    if od < ao:
        diffs.append(f"كوت أقل من المتوسط ({round(od - ao, 2)})")
    else:
        diffs.append(f"كوت أعلى من المتوسط (+{round(od - ao, 2)})")
    return " | ".join(diffs)


def compute_archive_outperformance(r, audit):
    sp_ratio = s_float(r.get("speed_score"), 50.0) / max(1.0, s_float(audit.get("avg_speed"), 50.0))
    cons_ratio = s_float(r.get("consistency"), 0.5) / max(0.05, s_float(audit.get("avg_cons"), 0.5))
    earn_ratio = (np.log1p(max(0.0, s_float(r.get("earnings"), 0.0))) / max(1.0, np.log1p(max(1.0, s_float(audit.get("avg_earn"), 1.0)))))
    idx_score = (sp_ratio * 0.45 + cons_ratio * 0.35 + earn_ratio * 0.20)
    return round((idx_score - 1.0) * 100.0, 2)


def score_race(runners):
    if not runners:
        return [], {}, [], None, [], []
    b = load_brain()
    audit = b.get("audit") if isinstance(b.get("audit"), dict) and "dist" in b.get("audit", {}) else audit_10_features([])
    ao = float(np.mean([clamp(s_float(x.get("odds"), 10.0), MIN_ODDS, MAX_ODDS) for x in runners]))
    ae = float(np.mean([max(0.0, s_float(x.get("earnings"), 0.0)) for x in runners])) or 1.0
    ms = float(np.max([max(1.0, s_float(x.get("speed_score"), 50.0)) for x in runners])) or 100.0
    ac = float(np.mean([s_float(x.get("consistency"), 0.5) for x in runners]))
    X = np.array([feat_v9(r, ao, ae, ms) for r in runners], dtype=float)
    raw = np.clip(b["model"].predict(X), 0.01, 0.99)
    probs = raw / np.sum(raw)
    out = []
    for r, pw in zip(runners, probs):
        od = clamp(s_float(r.get("odds"), 10.0), MIN_ODDS, MAX_ODDS)
        pw = float(pw)
        edge = (pw - 1.0 / od) * 100.0
        arch_perf = compute_archive_outperformance(r, audit)
        out.append({
            **r,
            "odds": round(od, 2),
            "ai_prob": round(pw * 100.0, 2),
            "fair_odds": round(1.0 / max(0.01, pw), 2),
            "value_edge": round(edge, 2),
            "kelly_pct": kelly_stake(pw, od),
            "archive_outperf_pct": arch_perf,
            "differentiators": compute_differentiators(r, ao, ae, ms, ac),
        })
    out.sort(key=lambda x: x["ai_prob"], reverse=True)
    horse_names_ordered = [f"#{idx+1} {x['horse_name']}" for idx, x in enumerate(out)]
    fav_horse = min(out, key=lambda x: s_float(x.get("odds"), MAX_ODDS)) if out else None
    high_odds_horses = sorted(
        [x for x in out if HIGH_ODDS_MIN <= s_float(x.get("odds"), 0.0) <= MAX_ODDS],
        key=lambda x: (s_float(x.get("value_edge"), -999.0), s_float(x.get("ai_prob"), 0.0)),
        reverse=True,
    )[:6]
    surprises = [x for x in out if (10.0 <= s_float(x.get("odds"), 0.0) <= MAX_ODDS) or s_float(x.get("value_edge"), 0.0) > 2.0][:6]
    return out, audit, horse_names_ordered, fav_horse, surprises, high_odds_horses


app = Flask(__name__)
HTML = """<!doctype html><html lang="ar" dir="rtl"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Quantum Turf V9</title>
<style>body{font-family:Tahoma,Arial,sans-serif;background:#0f172a;color:#e2e8f0;margin:0;padding:12px}.wrap{max-width:960px;margin:auto}.card{background:#1e293b;border-radius:12px;padding:14px;margin-bottom:14px}input,button{padding:7px 10px;border-radius:8px;border:1px solid #475569;background:#0f172a;color:#fff;margin:3px}button{background:#2563eb;border-color:#2563eb;font-weight:bold;cursor:pointer}.sec{background:#059669;border-color:#059669}.hcard{background:#0f172a;border:1px solid #334155;border-radius:10px;padding:12px;margin-bottom:10px}.hname{font-size:15px;font-weight:bold;color:#f8fafc;margin-bottom:4px}.hprob{font-size:12px;color:#93c5fd;border-bottom:1px solid #1e293b;padding-bottom:6px;margin-bottom:8px}.hgrid{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:6px;font-size:12px}.diff{margin-top:8px;padding-top:6px;border-top:1px dashed #334155;font-size:11px;color:#fde68a}.pos{color:#34d399;font-weight:bold}.neg{color:#f87171}.audit{font-size:11px;color:#cbd5e1;line-height:1.75;margin-top:8px;background:#0f172a;padding:8px;border-radius:8px}.srcbadge{display:inline-block;padding:2px 8px;border-radius:6px;font-size:11px;font-weight:bold;background:#1d4ed8;color:#fff;margin-bottom:6px}.top6box{background:#0f172a;border:1px solid #2563eb;border-radius:10px;padding:10px;margin-top:8px}.top6row{padding:6px 4px;border-bottom:1px solid #1e293b;font-size:12px;display:flex;justify-content:space-between;flex-wrap:wrap;gap:6px}.top6row:last-child{border-bottom:none}.favbox{background:#0f172a;border:1px solid #059669;border-radius:10px;padding:10px;margin-bottom:10px;font-size:12px}.surpbox{background:#0f172a;border:1px solid #d97706;border-radius:10px;padding:10px;font-size:12px;margin-bottom:10px}</style></head>
<body><div class="wrap"><div class="card"><h3>🏇 Quantum Turf Omni-Engine V9 — سيرفر PMU</h3>
<div class="srcbadge">مصدر السباق: {{src_mode}} | الكوتة: 2 → 70</div>
<form method="get" action="/"><input type="date" name="date" value="{{d}}"> R:<input type="number" name="r" value="{{r}}" min="1" max="20" style="width:60px"> C:<input type="number" name="c" value="{{c}}" min="1" max="20" style="width:60px">
<button type="submit">تحليل</button><button type="submit" formaction="/retrain" formmethod="post" class="sec">امتحان وتدريب الأرشيف</button></form>
{% if msg %}<p style="color:#34d399;font-size:12px">{{msg}}</p>{% endif %}
{% if audit and audit.total %}<div class="audit"><b>📊 امتحان الأرشيف ({{audit.total}} سجل) — المناهج: {{fn_list|join("، ")}}:</b><br>
المسافة: <b>{{audit.dist}}%</b> | المضمار: <b>{{audit.track}}%</b> | السائق: <b>{{audit.jockey}}%</b> | المدرب: <b>{{audit.trainer}}%</b> | الاتساق: <b>{{audit.cons}}%</b> | المال: <b>{{audit.earn}}%</b> | توب 5 كوانتي: <b>{{audit.q5}}%</b> | العمر: <b>{{audit.age}}%</b> | السرعة: <b>{{audit.speed}}%</b></div>{% endif %}
{% if h_names %}<div class="audit"><b>🐴 ترتيب الخيول في التنقط (من الأول حتى الأخير):</b><br>{{h_names|join(" ← ")}}</div>{% endif %}</div>
<div class="card"><h3>📋 تفاصيل الخيول، المناهج، التنقط، والمتمايزات ({{runners|length}})</h3>
{% for x in runners %}<div class="hcard">
<div class="hname">#{{loop.index}} — {{x.horse_name}} (رقم {{x.num_pmu}})</div>
<div class="hprob">التنقط (فوز AI): <span class="pos">{{x.ai_prob}}%</span> | عادل: <b>{{x.fair_odds}}</b> | هامش: <span class="{{'pos' if x.value_edge>0 else 'neg'}}">{{x.value_edge}}%</span> | Kelly: <b>{{x.kelly_pct}}%</b> | تفوق الأرشيف: <span class="{{'pos' if x.archive_outperf_pct>=0 else 'neg'}}">{{x.archive_outperf_pct}}%</span></div>
<div class="hgrid">
<div>الكوت والتنقط: <b>{{x.odds}}</b> ({{x.ai_prob}}%)</div>
<div>المسافة: <b>{{x.distance_m}}m</b></div>
<div>المضمار: <b>{{x.track}}</b></div>
<div>السائق: <b>{{x.jockey}}</b></div>
<div>المدرب: <b>{{x.trainer}}</b></div>
<div>الاتساق: <b>{{x.consistency}}</b> ({{x.musique or '-'}})</div>
<div>المال: <b>{{x.earnings}}</b></div>
<div>توب 5 كوانتي: <b>{{x.top5_quinte}}</b></div>
<div>العمر: <b>{{x.age}}</b></div>
<div>السرعة: <b>{{x.speed_score}}</b> (RK: {{x.km_record}})</div>
</div>
<div class="diff"><b>⚡ المتمايزات:</b> {{x.differentiators}}</div>
</div>{% endfor %}</div>
<div class="card"><h3>🏆 TOP 6 توقعات</h3><div class="top6box">
{% for x in top6 %}<div class="top6row">
<div><b>#{{loop.index}} — {{x.horse_name}}</b> (رقم {{x.num_pmu}})</div>
<div>فوز AI: <span class="pos">{{x.ai_prob}}%</span> | كوت: <b>{{x.odds}}</b> | عادل: <b>{{x.fair_odds}}</b> | هامش: <span class="{{'pos' if x.value_edge>0 else 'neg'}}">{{x.value_edge}}%</span></div>
</div>{% endfor %}
</div></div>
<div class="card"><h3>⭐ كوتة فافوري وخيول المفاجأة (ملح الكانتي)</h3>
{% if fav_horse %}<div class="favbox"><b>🎯 كوتة فافوري:</b> <b>{{fav_horse.horse_name}}</b> (رقم {{fav_horse.num_pmu}}) — الكوت: <span class="pos">{{fav_horse.odds}}</span> | فوز AI: <b>{{fav_horse.ai_prob}}%</b> | عادل: <b>{{fav_horse.fair_odds}}</b></div>{% endif %}
<div class="surpbox"><b>🚀 خيول كوتة مرتفعة (15 → 70):</b><br>
{% for h in high_odds_horses %}<div class="top6row"><div><b>{{h.horse_name}}</b> (رقم {{h.num_pmu}})</div><div>الكوت: <b>{{h.odds}}</b> | فوز AI: <span class="pos">{{h.ai_prob}}%</span> | هامش: <span class="{{'pos' if h.value_edge>0 else 'neg'}}">{{h.value_edge}}%</span></div></div>{% else %}<div>لا توجد خيول بكوت مرتفع ضمن هذا النطاق حالياً.</div>{% endfor %}
</div>
<div class="surpbox"><b>⚡ خيول المفاجأة (ملح الكانتي):</b><br>
{% for s in surprises %}<div class="top6row"><div><b>{{s.horse_name}}</b> (رقم {{s.num_pmu}})</div><div>الكوت: <b>{{s.odds}}</b> | فوز AI: <span class="pos">{{s.ai_prob}}%</span> | هامش: <span class="{{'pos' if s.value_edge>0 else 'neg'}}">{{s.value_edge}}%</span></div></div>{% else %}<div>لا توجد خيول مفاجأة بارزة في هذا السباق.</div>{% endfor %}
</div></div></div></body></html>"""


@app.route("/")
def index():
    d, r, c = s_str(request.args.get("date"), datetime.utcnow().strftime("%Y-%m-%d")), s_int(request.args.get("r"), 1) or 1, s_int(request.args.get("c"), 1) or 1
    raw_runners, src_mode = fetch_race(d, r, c)
    runners, audit, h_names, fav_horse, surprises, high_odds_horses = score_race(raw_runners)
    return render_template_string(HTML, d=d, r=r, c=c, runners=runners, top6=runners[:6], fav_horse=fav_horse, surprises=surprises, high_odds_horses=high_odds_horses, audit=audit, h_names=h_names, fn_list=FEATURE_NAMES, src_mode=src_mode, msg=s_str(request.args.get("msg"), ""))


@app.route("/retrain", methods=["POST"])
def retrain():
    b = train_brain()
    msg = f"تم امتحان وتدريب الأرشيف على {b['samples']} سجل ({b['trained_at']})"
    return f'<script>window.location.href="/?msg={requests.utils.quote(msg)}";</script>'


@app.route("/api/predict")
def api_predict():
    d, r, c = s_str(request.args.get("date"), datetime.utcnow().strftime("%Y-%m-%d")), s_int(request.args.get("r"), 1) or 1, s_int(request.args.get("c"), 1) or 1
    raw_runners, src_mode = fetch_race(d, r, c)
    runners, audit, h_names, fav_horse, surprises, high_odds_horses = score_race(raw_runners)
    return jsonify({"date": d, "r": r, "c": c, "odds_range": [MIN_ODDS, MAX_ODDS], "source": src_mode, "audit": audit, "horse_order": h_names, "features": FEATURE_NAMES, "top6": runners[:6], "fav_horse": fav_horse, "high_odds_horses": high_odds_horses, "surprises": surprises, "runners": runners})


def run_flask(port):
    load_brain()
    app.run(host="127.0.0.1", port=port, debug=False, use_reloader=False)


def open_webview_if_android(url):
    try:
        from jnius import autoclass
        PythonActivity = autoclass("org.kivy.android.PythonActivity")
        Intent = autoclass("android.content.Intent")
        Uri = autoclass("android.net.Uri")
        intent = Intent(Intent.ACTION_VIEW, Uri.parse(url))
        PythonActivity.mActivity.startActivity(intent)
        return True
    except Exception:
        return False


if __name__ == "__main__":
    port = s_int(os.environ.get("PORT"), 5000) or 5000
    t = threading.Thread(target=run_flask, args=(port,), daemon=True)
    t.start()
    url = f"http://127.0.0.1:{port}"
    print(f"🚀 {url}")
    if not open_webview_if_android(url):
        run_flask(port) if not t.is_alive() else t.join()
