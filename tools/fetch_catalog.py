"""Download the near-Earth asteroid catalog and NASA's NHATS list into data/.
Usage (from lab5/): python tools/fetch_catalog.py
Sources: JPL SBDB Query API and JPL NHATS API (ssd-api.jpl.nasa.gov)."""
import csv, json, os, urllib.parse, urllib.request

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
API = "https://ssd-api.jpl.nasa.gov/"
# elements are heliocentric ecliptic J2000: a [au], angles [deg], epoch [JD TDB]
FIELDS = "spkid,pdes,full_name,epoch,e,a,q,i,om,w,ma,n,H,diameter,albedo,spec_B,spec_T,condition_code"


def get(path, **params):
    url = API + path + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": "catalog-fetch/1.0"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.load(r)


os.makedirs(OUT, exist_ok=True)

neo = get("sbdb_query.api", **{"fields": FIELDS, "sb-group": "neo", "sb-kind": "a", "full-prec": "1"})
with open(os.path.join(OUT, "neo_elements.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(neo["fields"])
    w.writerows(neo["data"])
print(f"near-Earth asteroids: {len(neo['data'])} -> data/neo_elements.csv")

# no constraints: every NEA that passes NHATS at its widest limits (12 km/s, 450 days)
nhats = get("nhats.api", dv="12", dur="450", stay="8", launch="2020-2045")
rows = nhats["data"]
cols = ["des", "min_dv_dv", "min_dv_dur", "min_dur_dv", "min_dur_dur", "n_via_traj", "h", "min_size", "max_size", "occ"]
with open(os.path.join(OUT, "nhats.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(cols)
    for r in rows:
        w.writerow([r.get("des"), r.get("min_dv", {}).get("dv"), r.get("min_dv", {}).get("dur"),
                    r.get("min_dur", {}).get("dv"), r.get("min_dur", {}).get("dur"),
                    r.get("n_via_traj"), r.get("h"), r.get("min_size"), r.get("max_size"), r.get("occ")])
print(f"NHATS accessible NEAs: {len(rows)} -> data/nhats.csv")
