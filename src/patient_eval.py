r"""
patient_eval.py - Evaluasi PER PASIEN pada pasien RSNA yang tidak pernah dipakai.

Tahap: split -> extract -> infer. Bagian uji (--bagian test) hanya dibuka bila
KUNCI.json dan kode evaluasi sudah di-commit, dan hanya satu kali.

Aturan yang ditetapkan sebelum melihat prediksi:
  - seri utuh : >= 20 slice, tanpa posisi ganda, tanpa celah, cakupan >= 100 mm
  - bila pasien punya > 1 seri utuh: SeriesInstanceUID terkecil menurut abjad
  - label pasien = ada minimal 1 slice 'any' positif pada seri terpilih
  - urutan slice = proyeksi ImagePositionPatient ke normal irisan
"""
import argparse, io, os, struct, sys, warnings, zipfile, zlib
from pathlib import Path
import cv2
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent))
RSNA = Path(r"F:\rsna_data\rsna-intracranial-hemorrhage-detection")
OUT = Path("results/patient_eval")


def split(a):
    from sklearn.model_selection import train_test_split
    h = pd.read_csv(a.header, header=None, dtype=str, names=["f", "pat", "study",
                    "series", "ipp", "iop", "inst", "rows"]).drop_duplicates("f")
    h["id"] = h.f.str[:-4]
    l = pd.read_csv(RSNA / "stage_2_train.csv")
    l = l[l.ID.str.endswith("_any")].drop_duplicates("ID")
    h["label"] = h.id.map(dict(zip(l.ID.str[:-4], l.Label))).astype(int)
    P = h.ipp.str.split("|", expand=True).astype(float).values
    O = h.iop.str.split("|", expand=True).astype(float).values
    h["pos"] = (P * np.cross(O[:, :3], O[:, 3:])).sum(1)
    dipakai = set()
    for p in ("data/processed_384/metadata.csv", "data/processed/metadata.csv"):
        dipakai |= set(pd.read_csv(p).filename.str[:-4])
    dipakai |= set(pd.read_csv("data/external_rsna/labels.csv").original_id)
    h = h[~h.pat.isin(set(h[h.id.isin(dipakai)].pat))]

    def utuh(g):
        d = np.diff(np.sort(g.pos.values)); m = np.median(d)
        return (len(g) >= 20 and (d >= .01).all() and (d <= 1.5 * m).all()
                and d.sum() >= 100)
    ok = h.groupby("series").apply(utuh, include_groups=False)
    h = h[h.series.isin(ok[ok].index)]
    pilih = h.groupby("pat").series.min()
    nseri = h.groupby("pat").series.nunique()
    lab_semua = h.groupby("pat").label.max()
    s = h[h.series.isin(pilih)].sort_values(["pat", "pos"]).copy()
    s["urutan"] = s.groupby("pat").cumcount() + 1
    p = s.groupby("pat").agg(series=("series", "first"), n_slice=("id", "size"),
                             label=("label", "max"),
                             n_slice_positif=("label", "sum")).reset_index()
    v, t = train_test_split(p, test_size=.5, stratify=p.label, random_state=42)
    p["split"] = np.where(p.pat.isin(set(v.pat)), "val", "test")
    OUT.mkdir(parents=True, exist_ok=True)
    p.to_csv(OUT / "daftar_pasien.csv", index=False)
    s = s.merge(p[["pat", "split"]], on="pat")
    s[["pat", "series", "split", "urutan", "pos", "id", "label"]].to_csv(
        OUT / "daftar_slice.csv", index=False)
    print("pasien", len(p), "| >1 seri utuh", (nseri > 1).sum(),
          "| label berubah karena pilihan seri",
          int((lab_semua.reindex(p.pat).values != p.label.values).sum()))
    print(p.groupby("split").agg(pasien=("pat", "size"), positif=("label", "sum"),
                                 slice=("n_slice", "sum")))


def dari_bytes(raw):
    """Jalankan dicom_to_uint8 ASLI dari build_subset.py pada bytes DICOM."""
    import build_subset as b
    asli = b.pydicom.dcmread

    class PD:                          # dcmread(str(...)) -> baca dari memori
        dcmread = staticmethod(lambda _: asli(io.BytesIO(raw)))
    simpan, b.pydicom = b.pydicom, PD
    try:
        return b.dicom_to_uint8("memori")
    finally:
        b.pydicom = simpan


def baca_zip(ids):
    """Hasilkan (id, bytes) menurut urutan fisik di zip (cepat pada HDD)."""
    z = zipfile.ZipFile(str(RSNA) + ".zip")
    ids = set(ids)
    L = sorted((i.header_offset, i.compress_type, i.compress_size, Path(i.filename).stem)
               for i in z.infolist()
               if "stage_2_train/" in i.filename and Path(i.filename).stem in ids)
    assert len(L) == len(ids)
    with open(str(RSNA) + ".zip", "rb") as f:
        for off, ct, sz, nm in L:
            f.seek(off); hd = f.read(30); n, e = struct.unpack("<HH", hd[26:30])
            f.seek(n + e, 1); raw = f.read(sz)
            yield nm, zlib.decompress(raw, -15) if ct == 8 else raw


def slice_bagian(a):
    if a.bagian == "test":
        if (OUT / "DATA_UJI_DITUTUP.json").exists():
            raise SystemExit("Data uji sudah ditutup (DATA_UJI_DITUTUP.json).")
        import subprocess
        berkas = ["src/patient_eval.py", "src/patient_eval_test.py",
                  "results/patient_eval/KUNCI.json", "results/patient_eval/daftar_pasien.csv"]
        subprocess.run(["git", "ls-files", "--error-unmatch", *berkas], check=True, stdout=subprocess.DEVNULL)
        subprocess.run(["git", "diff", "--quiet", "HEAD", "--", *berkas], check=True)
        if (OUT / "test_prediksi_slice.csv").exists():
            raise SystemExit("Data uji sudah pernah dibuka.")
    s = pd.read_csv(OUT / "daftar_slice.csv")
    return s[s.split == a.bagian].reset_index(drop=True)


def extract(a):
    m = pd.read_csv("data/processed_384/metadata.csv").sample(40, random_state=1)
    beda = sum(not np.array_equal(dari_bytes(r), cv2.imread(
        f"data/processed_384/images/{i}.png", 0)) for i, r in baca_zip(m.filename.str[:-4]))
    print("uji praproses: 40 citra data latih, piksel berbeda pada", beda, "citra", flush=True)
    assert beda == 0
    s = slice_bagian(a); ix = {i: k for k, i in enumerate(s.id)}
    X = np.lib.format.open_memmap(a.cache, "w+", np.uint8, (len(s), 384, 384))
    import json, time
    gagal, t_pra = [], 0.0
    for k, (i, r) in enumerate(baca_zip(s.id)):
        t0 = time.perf_counter()
        try:
            X[ix[i]] = dari_bytes(r)
        except Exception as e:         # sama dengan build_subset.py: lewati
            gagal.append((i, str(e)[:120])); print("GAGAL", gagal[-1], flush=True)
        t_pra += time.perf_counter() - t0
        if k % 5000 == 4999: print(k + 1, flush=True)
    pd.DataFrame(gagal, columns=["id", "alasan"]).to_csv(OUT / f"{a.bagian}_gagal.csv", index=False)
    json.dump({"ms_praproses_per_slice": 1000 * t_pra / len(s)}, open(OUT / f"{a.bagian}_waktu_praproses.json", "w"))
    X.flush(); print("selesai", len(s), "gagal", len(gagal))


def waktu(a, s, X, A, B, lg, apply_clahe):
    """Waktu jalur sistem lengkap per pasien (gate -> CLAHE -> model), 200 pasien acak."""
    import json, time
    K = json.load(open(OUT / "KUNCI.json"))
    g = s.groupby("pat").indices
    baris = []
    for u, p in enumerate(np.random.default_rng(42).choice(sorted(g), 210, replace=False)):
        x = [np.array(X[i]) for i in g[p]]
        t = time.perf_counter()
        kb = [i.std() < K["gate_kontras"] or cv2.Laplacian(i, cv2.CV_64F).var() < K["gate_ketajaman"] for i in x]
        for m, xs in ((A, [i for i, k in zip(x, kb) if not k]),
                      (B, [apply_clahe(i) for i, k in zip(x, kb) if k])):
            for j in range(0, len(xs), 32): lg(m, xs[j:j + 32])
        if u >= 10: baris.append((len(x), time.perf_counter() - t))      # 10 pertama: pemanasan
    pd.DataFrame(baris, columns=["n_slice", "detik"]).to_csv(OUT / f"{a.bagian}_waktu_inferensi.csv", index=False)


def infer(a):
    import timm, torch
    from clahe import apply_clahe
    from quality_gate import estimate_noise_sigma
    app = {}
    for ln in open("deploy_model/app.py", encoding="utf-8"):
        for k in ("BACKBONE", "CAL_A", "CAL_B", "THRESHOLD_A", "THRESHOLD_B"):
            if ln.startswith(k + " "): app[k] = eval(ln.split("=", 1)[1].split("#")[0])
    print(app)
    M = torch.tensor((.485, .456, .406)).view(1, 3, 1, 1).cuda()
    S = torch.tensor((.229, .224, .225)).view(1, 3, 1, 1).cuda()

    def muat(p):
        m = timm.create_model(app["BACKBONE"], pretrained=False, num_classes=1, in_chans=3)
        m.load_state_dict(torch.load(p, map_location="cpu")); return m.cuda().eval()
    A, B = muat("deploy_model/synapse_model.pt"), muat("deploy_model/synapse_model_b.pt")

    @torch.no_grad()
    def lg(m, x):
        x = torch.from_numpy(np.stack(x)).cuda().float().div(255)[:, None].expand(-1, 3, -1, -1)
        return m((x - M) / S).float().cpu().numpy().ravel()
    # kecocokan dengan hasil lama pada 64 citra uji lama
    d = pd.read_csv("data/processed_384/metadata.csv"); d = d[d.split == "test"].head(64)
    im = [cv2.imread(f"data/processed_384/images/{f}", 0) for f in d.filename]
    sg = lambda v: 1 / (1 + np.exp(-v))
    print("selisih maks vs hasil lama  A", np.abs(sg(lg(A, im[:32])) - np.load("results/ablation/A_rsna_probs.npz")["p"][:32]).max(),
          " B", np.abs(sg(lg(B, [apply_clahe(i) for i in im[:32]])) - np.load("results/ablation/B_rsna_probs.npz")["p"][:32]).max(), flush=True)
    s = slice_bagian(a); X = np.load(a.cache, mmap_mode="r"); assert len(X) == len(s)
    la, lb, kon, blur = [], [], [], []
    for k in range(0, len(s), 32):
        x = [np.array(i) for i in X[k:k + 32]]
        la.append(lg(A, x)); lb.append(lg(B, [apply_clahe(i) for i in x]))
        kon += [float(i.std()) for i in x]
        blur += [float(cv2.Laplacian(i, cv2.CV_64F).var()) for i in x]
        if k // 32 % 200 == 0: print(k, flush=True)
    waktu(a, s, X, A, B, lg, apply_clahe)
    s["logit_a"], s["logit_b"] = np.concatenate(la), np.concatenate(lb)
    s["prob_a"], s["prob_b"] = sg(s.logit_a), sg(app["CAL_A"] * s.logit_b + app["CAL_B"])
    s["kontras"], s["blur"] = kon, blur
    s = s[~s.id.isin(pd.read_csv(OUT / f"{a.bagian}_gagal.csv").id)]
    s.to_csv(OUT / f"{a.bagian}_prediksi_slice.csv", index=False); print("selesai", len(s))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("tahap", choices=["split", "extract", "infer"])
    ap.add_argument("--header"); ap.add_argument("--cache")
    ap.add_argument("--bagian", choices=["val", "test"], default="val")
    a = ap.parse_args(); globals()[a.tahap](a)
