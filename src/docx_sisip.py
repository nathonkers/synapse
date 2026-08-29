r"""
docx_sisip.py - Alat bantu menyisipkan paragraf, tabel, dan FIELD SITASI Word
ke dalam dokumen .docx yang sudah ada.

Kenapa perlu field sitasi, bukan teks biasa:
  Naskah laporan memakai pengelola sitasi bawaan Word. Sitasi tersimpan
  sebagai field (CITATION <tag>), bukan teks. Kalau rujukan baru ditulis
  sebagai teks biasa, ia akan terlihat benar saat dicetak tetapi TIDAK ikut
  diperbarui saat daftar pustaka di-refresh, dan tidak dikenali Word sebagai
  rujukan. Fungsi di sini membangun struktur field yang sama persis dengan
  yang dihasilkan Word.
"""

import copy

from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.text.paragraph import Paragraph


def _run(teks=None, contoh=None):
    """Buat <w:r>; kalau `contoh` diberikan, format run-nya ditiru."""
    r = OxmlElement("w:r")
    if contoh is not None:
        rpr = contoh.find(qn("w:rPr"))
        if rpr is not None:
            r.append(copy.deepcopy(rpr))
    if teks is not None:
        t = OxmlElement("w:t")
        t.set(qn("xml:space"), "preserve")
        t.text = teks
        r.append(t)
    return r


def sisip_paragraf_setelah(par, teks, gaya_dari=None):
    """
    Sisipkan paragraf baru tepat setelah `par`.

    Format paragraf & huruf ditiru dari `gaya_dari` (default: `par`) supaya
    paragraf baru menyatu dengan naskah, termasuk indentasi dan spasi.
    """
    sumber = gaya_dari if gaya_dari is not None else par
    baru = OxmlElement("w:p")
    ppr = sumber._p.find(qn("w:pPr"))
    if ppr is not None:
        baru.append(copy.deepcopy(ppr))
    contoh_run = sumber._p.find(qn("w:r"))
    if teks:
        baru.append(_run(teks, contoh_run))
    par._p.addnext(baru)
    return Paragraph(baru, par._parent)


def tambah_sitasi(par, tag, teks_tampil, lang="1033"):
    """
    Tambahkan field sitasi Word ( CITATION <tag> ) di akhir paragraf.

    `teks_tampil` adalah hasil render yang disimpan sebagai cache field,
    sehingga sitasi tetap terbaca walau dokumen dibuka tanpa memperbarui field.
    """
    contoh = par._p.find(qn("w:r"))

    def fld(tipe):
        r = _run(contoh=contoh)
        f = OxmlElement("w:fldChar")
        f.set(qn("w:fldCharType"), tipe)
        r.append(f)
        return r

    par._p.append(fld("begin"))
    r = _run(contoh=contoh)
    it = OxmlElement("w:instrText")
    it.set(qn("xml:space"), "preserve")
    it.text = ' CITATION ' + tag + ' ' + chr(92) + 'l ' + lang + ' '
    r.append(it)
    par._p.append(r)
    par._p.append(fld("separate"))
    par._p.append(_run(teks_tampil, contoh))
    par._p.append(fld("end"))
    return par


def sisip_tabel_setelah(par, data, doc, gaya="Table Grid", tebal_header=True):
    """
    Sisipkan tabel baru setelah `par`. `data` adalah list of list (baris x kolom),
    baris pertama dianggap header.
    """
    tbl = doc.add_table(rows=len(data), cols=len(data[0]))
    try:
        tbl.style = gaya
    except KeyError:
        pass
    for i, baris in enumerate(data):
        for j, nilai in enumerate(baris):
            sel = tbl.cell(i, j)
            p = sel.paragraphs[0]
            run = p.add_run("" if nilai is None else str(nilai))
            if i == 0 and tebal_header:
                run.bold = True
    par._p.addnext(tbl._tbl)      # pindahkan dari akhir dokumen ke posisi ini
    return tbl


def cari_paragraf(doc, potongan):
    """Paragraf pertama yang memuat `potongan`."""
    for p in doc.paragraphs:
        if potongan in p.text:
            return p
    return None


def tambah_teks(par, teks):
    """Tambahkan potongan teks di akhir paragraf, meniru format run pertama."""
    par._p.append(_run(teks, par._p.find(qn("w:r"))))
    return par
