"""Score contact-cutting parameters against the identity review. Usage: eval_contact_cut.py <tracks.json> <review.json> <review page index.html>
'different' tracks should get a contact cut at or before the time the reviewer saw the identity change; 'same' tracks should be cut as little as possible."""
import itertools, json, re, sys
sys.path.insert(0, "src")
from videoanalyst.track_contact import ContactParams, cut_identities

tracks = json.load(open(sys.argv[1]))["tracks"]; review = json.load(open(sys.argv[2]))
page = json.loads(re.search(r"const DATA=(\{.*?\});\nconst KEY", open(sys.argv[3], encoding="utf-8").read(), re.S).group(1))
crop_t = {t["id"]: [c["t"] for c in t["crops"]] for t in page["tracks"]}
w0, w1 = review["window_seconds"]; start = 544.0
rows = []
for cover, swallow, enter, exit_ in itertools.product((0.2, 0.3, 0.4, 0.5), (None, 0.6), (1, 2), (2,)):
    out = cut_identities(tracks, ContactParams(cover_threshold=cover, swallow_inside=swallow, enter_run=enter, exit_run=exit_))
    by = {}
    for r in out:
        by.setdefault(r["track_id"], []).append(r)
    caught = late = 0
    margins = []
    same_cut = same_total = same_obs = same_contact_obs = 0
    for k, v in review["tracks"].items():
        tid = int(k); obs = sorted(by.get(tid, []), key=lambda r: r["timestamp_seconds"])
        if v["verdict"] == "different":
            change_t = crop_t[tid][v["change_before_crop"]] if v.get("change_before_crop") is not None else None
            first = next((r["timestamp_seconds"] - start for r in obs if r["identity_state"] == "contact"), None)
            if first is not None and change_t is not None and first <= change_t + 1e-6: caught += 1; margins.append(round(change_t - first, 1))
            else: late += 1
        elif v["verdict"] == "same":
            inwin = [r for r in obs if w0 <= r["timestamp_seconds"] - start < w1]
            same_total += 1; same_obs += len(inwin); same_contact_obs += sum(r["identity_state"] == "contact" for r in inwin)
            same_cut += any(r["identity_state"] == "contact" for r in inwin)
    rows.append((cover, swallow, enter, caught, late, same_cut, same_total, round(same_contact_obs / max(1, same_obs), 3), margins))
print("cover swallow enter | swaps cut in time (of 4) late/missed | 'same' tracks cut (of 13) | share of same-track obs in contact | seconds before change")
for r in rows: print(f"{r[0]:.1f}   {str(r[1]):5s}   {r[2]}   | {r[3]}  {r[4]} | {r[5]}/{r[6]} | {r[7]} | {r[8]}")
