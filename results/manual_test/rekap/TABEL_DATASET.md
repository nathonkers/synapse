# Semua dataset

Data latih Model A dan B yang dipakai web: 27.999 citra RSNA (12.779 pasien). Tidak ada citra rumah sakit di dalamnya.

| Dataset | Sumber | Citra | Pasien | Asal label | Kegunaan | Pasien yang juga ada di data latih |
|---|---|---|---|---|---|---|
| Latih | RSNA | 27.999 | 12.779 | label RSNA | melatih Model A dan B | - |
| Validasi per irisan | RSNA | 6.001 | 4.731 | label RSNA | validasi saat pelatihan, kalibrasi Model B | 3.606 (4.722 citra) |
| Uji per irisan | RSNA | 6.000 | 4.778 | label RSNA | metrik utama, ambang lama 68,8 | 3.624 (4.700 citra) |
| Validasi per pasien | RSNA | 44.587 | 1.318 | label RSNA | ambang 72,2 dan aturan >= 3 irisan | 0 |
| Uji per pasien (ditutup) | RSNA | 44.094 | 1.319 | label RSNA | uji akhir dan degradasi | 0 |
| Set 1 | RSNA, bukan RSISM | 3.000 | 2.654 | label RSNA | uji manual | ada; 2.341 citra (78,0%) |
| Set 2 | RSISM | 3.000 (2.996 berlabel) | 539 | dokter, per irisan (pernyataan peneliti; berkas bukti tidak tercatat) | uji manual eksternal | tidak ada citra RSISM di data latih; kecocokan identitas tidak tercatat |
| ICHRSISM | RSISM | 1.403 | 39 | dokter, per irisan (pernyataan peneliti; berkas bukti tidak tercatat) | uji sensitivitas | sama seperti Set 2; 38 pasien juga ada di Set 2 |
| Koleksi RSISM | RSISM | 268.382 | 681 folder | tidak tercatat | sensus kualitas (sampel 20.000), sumber Set 2 dan ICHRSISM | sama seperti Set 2 |
| Berlabel SMC | RSUD SMC | 604; 585 tanpa duplikat | 40; 39 tanpa duplikat | 91 perdarahan: dokter (menurut skrip); 513 normal: nama folder | uji Model A dan B, ambang ketajaman 255, kalibrasi noise (300 citra) | tidak ada citra SMC di data latih; kecocokan identitas tidak tercatat |
| Koleksi SMC | RSUD SMC | 867 citra JPG (1.157 berkas) | 45 folder | akhiran nama folder `_ICH` | sumber data berlabel SMC | sama seperti berlabel SMC |
| CT SCAN PENDARAHAN | tidak tercatat | 30 | tidak tercatat | tidak tercatat | tidak tercatat | tidak tercatat |

Total citra sumber: 1.143.284, yaitu RSNA 874.035 (752.803 latih + 121.232 uji kompetisi), koleksi RSISM 268.382, dan koleksi SMC 867. Baris lain di tabel adalah bagian dari koleksi ini, kecuali CT SCAN PENDARAHAN yang sumbernya tidak tercatat dan tidak dihitung.
