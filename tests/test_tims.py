"""timsTOF recordings: the zstd decoder, the reader against folders written here, and searches of simulated runs with ion mobility."""
from __future__ import annotations

import base64
import sqlite3
import struct
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from test_mixture import C13, MASS, PROTON, WATER, _fasta, _fragments, _peptides

import cupella
from cupella import _cupella_ext as ext
from cupella.library import load_tsv_library
from cupella.tims import is_tims, read_tims


def _random(n: int, seed: int) -> bytes:
    out, v = np.empty(n, dtype=np.uint8), seed
    for i in range(n):
        v = (v * 1103515245 + 12345) & 0x7FFFFFFF
        out[i] = (v >> 16) & 0xFF
    return out.tobytes()


def _numbers(n: int, seed: int) -> np.ndarray:
    out, v = np.empty(n, dtype=np.uint64), seed
    for i in range(n):
        v = (v * 1103515245 + 12345) & 0x7FFFFFFF
        out[i] = v >> 16
    return out


def _sparse(n: int, every: int, kinds: int) -> bytes:
    r = _numbers(n, 11)
    return np.where(r % every == 0, r // every % kinds, 0).astype(np.uint8).tobytes()


def _steps(n: int) -> bytes:
    r = _numbers(n, 5)
    return (np.cumsum(r % 9 == 0) * 257 + r % 3).astype("<u4").view(np.uint8).reshape(-1, 4).T.tobytes()


# Frames of the zstd program at several levels, with what they use of the format. Modes of the three codes: p usual, r one symbol, f own table, R table of the block before.
_FRAMES = [
    ('_sparse(2_000, 40, 60)',     # huffman fse 1 modes pfp
     'D77#BV9*9F1ps1%4HMvSodf6yX@cWmMfYI6;aU7P1(}G0Q0G!vm^5w^u=TW;daW22Ebwqj=pv&>MZniEu~9lZAfSV!P;EXD(Ktr~a11`U03~)Y5#laB8%zwtGk%VI8wq|G&Sto5=dqdabadpi0Sf@`'
     '^5DoX*-+md`A<+ZB)F7u91^TM&fRaOIzxX#K_)g(oWL0D;xjhFISNN`qPRg}jA9!r7@k-'),
    ('_sparse(140_000, 400, 2)',     # huffman direct 4 modes frf; literals raw modes prp
     'D77#Bpx`0`04xdsrWFl<5DNec01E(BRaI40RaI40Rh6o$s;a80s;a80s#R50RaI40RaI5hs;a80s;a80s;Vl0te6n;V*nBuK>&duu!3L&!3hCFkPtjWKtUK%r)@nrI(uc$<7d!K(XJox)Wycp9rC!0'
     'oc_;3yJx%?4(F$zsU6P|E0<O7AnwF9z`waCRa@{8gRucw@j5xb5pHO0b($bmfGhxHUBc3dmlE8sT;>c2O=T`Kz0b+OyA#g@vLfbX6!G3VBB0{{Gecb-CBf5FJv_qdBj@7*Gs~uW&d~zA#z}($-?SHD'
     's%EyUtOV(Tnl#Jv)z4czAe1VY_-z4a4WnwRKvBoe7j}kQN<vjOSz$cnfTSc|7_3~b%Ldx6qF~Z1Qqc<CV6E%ClNky@Z{dW+|2xC6I)!tvJQhd5A>H>=>+dTU6-@#F_y7R_0RRC20RRC20RRC20RRC2'
     '0RRC20RRC20RRC25D)-uD!jbHoA|*W`>Qa9!r3ZZpm3E6zpe1FifL5Ly}}SG_6bc?HU'),
    ('_sparse(270_000, 400, 2)',     # huffman direct 1 modes fff; treeless 1 modes RRf; literals raw modes RRR
     'D77#Bps*eU01OWR;)eu)5U;BK|NsB`f2&q?Re$xWRe-Ii5ckjm5s^TIh|>WQ_)ie{5d=;UKoBSphN3{E58HY<6b<_*sBBeG9{6Gd=9xRyGO6`n`>7yMV?O{(?Bek5AbEx}GNgN^vw&(fQxb_!+oznL'
     'A*shd>)}hALjVtU9f@_W1Lj=P2`_hn+*>1oH}F3ye2QeP{vsVVOqGc0&%grf6>D}D!Jpq9jp%8Ie1#mYSV64@S85=101Z<vm;@m*z>Zf$TPnT`8zm~8rufI+8ri$7S)k#EC(0&sjLTWfWqu8%*r(-b'
     '4yVszaK@ZPKIa>OisjoTH3quPer~u+#u360U&|vX6v!H{Hb(P0=z4VLy!_KIV0#2G-OicLnVX+Q<3qAF<CD6}QJ#QxrlnsC;+Vndz4tK83Lykh&p%|@m{4VlE_iFAw`<)5eXXum=W+3X5KiXRXF|MY'
     'OU5Z1HW}4~#y}NI3cS1aGv+W#i~nqK^BdzNcPcO^^iQsan}@^!W0ewUV1x`CwuQATv6nE9>c2_|Zc#R^Sgod1P%Fc@0UGW+dpj*R?|JCFA&ugt`QpQAX|ei%p~HH<uqKc`tb5~iXd&pJ<UtY#1K?0%'
     '&iV3bj)dCF`^Ey1`m7EBqXh&1zxw}ORaO6A|NjSotN0T55d;(j6a@Yg3<N<S1foD5&Z`e#sPf^6ts7kD5N9AUco2uSshEG+C55bo*grC9rwr)4l6zWdM<K9gVC(+o1A<$?2kXvSh%(>!$%aoBCJ5K)'
     '=j|c(8UnBfPI-Zpn=;<5q+sGKHCBav!rZ0vh#um5FiPvNdzmaQ9qa8XPXxt_@1*3cK?gLvEFbw8;ZwN4NSfhFJe?6Y@lB*wCtZv|<QcQk^xv{~0I9uq^&vjHJ5K?ni<<k%@yy3Dw`5%D7b@^>NEerT'
     'IW4Ku^|aF_3xrD74LMk$uOw;}#?pl{AT+QkLT<h7kG>_x90>YeK+9|6Gvb(nXDP3Tzbf`mQNh9%6rDWqH9Gg{5QnY~?LrFywHLi8f3!FvtZ&crm+~587$sixLB8UI$})w}{Gc>}pq81EQX3)E1=Qjs'
     'x(-P2JmP3;XL>LXU|@<xK3&9V4lj)fH#3Tpfsu~uRm~rQlVpSJn+a$S7n@G3jM0V1O-2{*S3`OdfXlSRevddBLe?Qkr5vC@N)=TDWQC~tkvrfJA=F+6XdRR$oMYRTslmQ-*BiIoM{L`WcX^kri8un('
     'vOZx#RpkHx2muHDTfYcViX_eBLP`81BNHR!wuOAfOwyDF'),
    ('_sparse(270_000, 400, 2)',     # huffman direct 4 modes frf; treeless 4 modes frf; literals raw modes prp
     'D77#Bps*eU04xdsrWFl<5DNec01E(BRaI40RaI40Rh6o$s;a80s;a80s#R50RaI40RaI5hs;a80s;a80s;Vl0te6n;V*nBuK>&duu!3L&!3hCFkPtjWKtUK%r)@nrI(uc$<7d!K(XJox)Wycp9rC!0'
     'oc_;3yJx%?4(F$zsU6P|E0<O7AnwF9z`waCRa@{8gRucw@j5xb5pHO0b($bmfGhxHUBc3dmlE8sT;>c2O=T`Kz0b+OyA#g@vLfbX6!G3VBB0{{Gecb-CBf5FJv_qdBj@7*Gs~uW&d~zA#z}($-?SHD'
     's%EyUtOV(Tnl#Jv)z4czAe1VY_-z4a4WnwRKvBoe7j}kQN<vjOSz$cnfTSc|7_3~b%Ldx6qF~Z1Qqc<CV6E%ClNky@Z{dW+|2xC6I)!tvJQhd5A>H>=>+dTU74!)Jx0DPE01E&M0II60s;a80s;a6A'
     'RaI40RaI40RaFhDs;a80s;a80stT&As;a80s;a8027soR5D-5A5*UGC5IlkaAwUR52oi+ggdso>24Nr&hV!ToCd1TCYlDp%wC2!9l36jY<WGi8-2tdY+=0xlfhF$pz;jpcz($dmI`XOs;(Uk)(7Jkv'
     '5!%*F`lzC34q!uk=%We4%)B`Z8X>3bZj%G{x<ei}Cnh<X6DLFv3l-gB_Ken0)3nJU^mXUp=qGa(FD(P!Yqcm+iQ+H-$upG9hQ&Ucf?3+ZYH{;(f9~dFW-o-!+hjF8@rpZ>=O<eMlD@Rw;c1YshTQDu'
     '!IbmV@NaAk2h|OS&Feid*bqAw0KCpL0{o@&;29hRp#%dgSN;d{cMP(jU=`o$@HBE4qIHuA5ClB|0C)fa00962009620096200<BOS^xM%K5pU1jN%f7!BjX)g)%EP'),
    ('_sparse(270_000, 400, 2)',     # huffman direct 1 modes fff; literals rle modes fff; literals raw modes RRR
     'D77#Bps*eU09+6N0!0IW5dZ)G|NsC0|NmbBfXApneeeR2NJPdu68KLb2qXv~2owYe0fG=91S=3mVMN{54?1Q+rCIYV1C$P+w>Ds2)2Wt8tzWS(fm74fdAvFPknw<@QX0{(-=Z;c#X+f@0=?hFr>#@Y'
     '&+O~*-u3X6%^|~sT1R5%E6Z$4CTY28<ldSIkbseVWJ}l<8x}rAgOJW{@FLtx1Y(3lFW`k<nPg`X_>AgkL|Z!Kt2-2SA%9wpsMNqZfCiZWibTmL<1UvFuSRXD@>3IPW=%-sQ`%*X@{E|ssq+^cdY-qD'
     'B;V}klnnfzQAo5FxgwwX;Ec(ldfttqqJE>1;(=~6VQ#pN=|k|6=I2O(1~&z=-l~m>jIF8LRjC>65ziU<F3|(DaI*-qnTwsKPu21vNuT)%>oF)#pqaCD!-6<2xZm4{32TW2g26vzRZD>FxVfn=QhIDM'
     '(B^Yxeed8VVx^Wl&uhdA?LI54_Pj6KE!H_B*3GDS_!+0j8K|n00^eyr0|}$F`Dcs!-`tbjDTF!Us?0<6m_2j|Vgj^0cUJr>!n?r;nK^6=s9R$%_>8JwCB(4cM#FNbqU^eIg@v*BDaM^=X{Y79=b?8)'
     '8g-TX#o@GySa-nCh@LMjDWrdLZ?p_M2!W_Q)Je!e9B~2!wig)6jUtyT4Cmb=4)!t&5McwH4*-<}0f51%U>^Vjkr<h>4H8&E06{=O0D(Xdga9E>2oi(<Ay5zkgd)Ho5NGr511Fc`y5|~A$N`0Q7+fw^'
     'aPUVaA<BU0%C0x%5rsfQ{MP-A2h>}@pSrWwR^}TBvf-0dli^-clzMBgA%OM3DG*X_`ZT6)mu446o$Q=O)FZ@h5C6zrY1Dgd8B97h1XckfZdXyf_?DDxH#zgc3J!!*7$bZ#i42JhSHg8hT*Nn#qO~>`'
     'c`3a}FlM7k2RDe(VUDjvP=svNlpB`mehPQ}v@w{X3|1@V<oG<1>z8l_)sbp<vIl+Fm01WnEs_)FYGrWwECQKgTA>bd_8|PSgA$Nb9|xs!mdeW5v;(!c$r1rYo&uX9$gQ{eNK$6WD2KrKKZSG#J|mWt'
     '?2Neye^snKMFsa36b&Adb<KS`CHAK(=yOMe76LLaI+Z!CkqGMt(EpO;GHV~GbmP%Ap}MBf0$_1zbhxc*I4QL;)la~SlgK+j;3eW{gwFI}xeTt4DP6?#vuJZtAlyt2Cqo4tSFG|Mf-`C}7fb%bK|n_9'
     'Or=OLMi+vcj3RDTLplm@W?EwH(V(|S6)FdUPXpv4yihQ=OBbq>KW;W5K<j)o;k<2Il7`lmyH?zCjkw*0yz?&E5#a{ZR-N$8F9iVr5CH)S{9C^W4WpvU?l_6O5DUjnn_w|Q4!4l6orxry'),
    ('_steps(900)',     # huffman fse 4 modes fff
     'D77#BU=R)c7XT*UaSagQ2iUJG8)p1wr4Nm50B!(m0J1#G@@C#>G#kw(lhI@{7|aD@xl}9`ilt(qR4Nq;C8op^$|RP=aXgtwAd!e90+B!<kB6hda4;H;hC;DGC=`f9A_2n*7=eHf@BxMo1w+ALC=_18'
     '>k?k~ec#u02d=;!2;9LS00;mCfIzxir`zdpx!cXY;cz#cZQpF$X4h;qT1_^S#bmJ<>;-$dT(6d^)oQU=E7dBsN~u&S6)J_QQ+16()pcE)PN!3CDv?H|(ug!7(IXK}i$pX{hiDoU0);@I(C703eLS8{'
     'r_-4^^UUGM^1P7)(kK-Ad^(*^XOr1%GMCF{bE!-wdu8AE$)vJR_DE!ZG#Zh}Bl2iG9*xCfu}CZyhr}U~I3x;%!(dPt3<85Z|Koo=zyE&wZ{L6WuKV^~_vyNx>w2$;=Qy7Cdc7Rac{zUbaNfPU@7=u%'
     'fGjr3?2W=8kmvOr=iNJ94tKL{wHl2^o6Te~*vr*Qq3V;VL>h_c(8tr^%$m%_Qi&xIM}xs&BoOeyP#_Eh0f2V9)n>EU?4QN{SO35MzyJUL)#_h;-?v_^{?%%&QmNDFR63nTp;4$bfbyteRb?}hBq<CB'
     '(Cn(sa<oh#GBh$JNeb(<|8E4Fhu<r|&FU&Wtco5XcZqv-c(~k&7vCF(h>QN0_zGNNBLJ48M0mQux09PD)<L~FDZ>8W#Sa|reDRqvAZuO0JV#=|J-m{~v7lu)(U)BM$arMNQS2Jx*yw7HduD|)V-z*+'
     'N`@AHOp|V)&}dr24F-0s*sw{<zTIV%$Sevl)nP8KdD#5-Qag5HCzTDvu~18d+S%cZNUBdS!ooq+@jFSZN3uFtV7RKabEvMyPRKBpq+p*P>PMuEIaJwPtWlG$I>AUL8VxQU?z3R$*SmQ0eWN6+oWbkQ'
     '0!ug^>IT+n6Xp^ki>*w8i+o_8r>y+b{K8;87*1Rc|3Suc)V+lP&BTLtDH<5B8OrUkE~laf3I'),
    ('bytes(300_000)',     # literals raw modes ppp; rle
     'D77#Bpx~1P08{_~5C8xH0Q>(rzybmQ5C8+81ON'),
    ('_sparse(2_000, 400, 5)',     # literals raw modes rrp
     'D77#BV9*B5003YB00IC30096500967PyzraDxcg>QJ+5'),
    ('_random(40, 3)',     # raw
     'D77#BASgir08_(#c#gD9w@5E-Mm-tja3oB-pyOElcy#)Vv6Wn}wK5V@{*%!oEC'),
]


@pytest.mark.parametrize("plain, packed", _FRAMES, ids=range(len(_FRAMES)))
def test_zstd_frames_are_decompressed(plain: str, packed: str) -> None:
    data = base64.b85decode(packed)
    assert ext.unzstd(data) == eval(plain)
    for cut in range(0, len(data) - 1, max(1, len(data) // 40)):
        with pytest.raises(RuntimeError, match="zstd"):
            ext.unzstd(data[:cut])
    r = np.random.default_rng(0)
    for _ in range(300):                                # damaged data end in an error or in other bytes, never in a crash
        broken = bytearray(data)
        for k in r.integers(0, len(data), int(r.integers(1, 4))):
            broken[k] = int(r.integers(0, 256))
        try:
            ext.unzstd(bytes(broken))
        except RuntimeError:
            pass


# Scales like those of a real instrument
_MASS = {"DigitizerTimebase": 0.2, "DigitizerDelay": 25_900.0, "T1": 25.0, "T2": 26.0, "dC1": 12.0, "dC2": 5.0, "C0": 300.0, "C1": 152_400.0, "C2": 0.004, "C3": 0.0, "C4": 0.0}
_MOBILITY = {"C0": 1.0, "C1": 926.0, "C2": 217.38, "C3": 74.22, "C4": 33.33, "C5": 1.0, "C6": 0.025879, "C7": 130.239}
_SCANS = 927
_WARM = (25.4, 26.1)                                    # temperatures while measuring: they move the mass scale by a few ppm


def _bin(mz: np.ndarray) -> np.ndarray:
    c = _MASS
    b = np.sqrt(1e12 / (c["C1"] * (1 + 1e-6 * (c["dC1"] * (c["T1"] - _WARM[0]) + c["dC2"] * (c["T2"] - _WARM[1])))))
    s = np.sqrt(np.asarray(mz) + c["C4"])
    return (c["C0"] + b * s + c["C2"] * s**2 - c["DigitizerDelay"]) / c["DigitizerTimebase"]


def _scan(mobility: np.ndarray) -> np.ndarray:
    c = _MOBILITY
    volt = c["C7"] / (1.0 / np.asarray(mobility) - c["C6"])
    return c["C0"] + c["C4"] + (volt - c["C2"]) * (c["C1"] - c["C0"]) / (c["C3"] - c["C2"])


def _ions(rng: np.random.Generator, mz: np.ndarray, mobility: float, amount: np.ndarray) -> np.ndarray:
    """Points (scan, bin, signal) that ions of the given amounts leave in one frame: every 40 units one ion, scattered as in a real instrument."""
    n = rng.poisson(np.asarray(amount) / 40.0)
    at = np.repeat(_bin(mz), n)
    return np.column_stack([np.rint(rng.normal(float(_scan(mobility)), 9.0, at.size)), np.rint(rng.normal(at, 1.0)), 20 + rng.integers(0, 41, at.size)]).astype(np.int64)


class _Folder:
    """Writes a .d folder. The zstd frames hold the data as they are."""

    def __init__(self, path: Path) -> None:
        self.path, self.frames, self.data = path, [], bytearray()
        path.mkdir()

    def add(self, minute: float, kind: int, points: list[np.ndarray]) -> int:
        p = np.concatenate([np.empty((0, 3), dtype=np.int64), *points])
        p = p[(p[:, 0] >= 0) & (p[:, 0] < _SCANS) & (p[:, 1] >= 0)]
        cell, of = np.unique(p[:, 0] * 1_000_000 + p[:, 1], return_inverse=True)
        scan, at, signal = cell // 1_000_000, cell % 1_000_000, np.bincount(of, weights=p[:, 2], minlength=cell.size).astype(np.int64)
        first = np.concatenate([[True], scan[1:] != scan[:-1]])[: scan.size]
        step = np.where(first, at + 1, at - np.concatenate([[0], at[:-1]])[: at.size])
        words = np.concatenate([[_SCANS], 2 * np.bincount(scan, minlength=_SCANS)[:-1], np.column_stack([step, signal]).ravel()]).astype("<u4")
        plain = words.view(np.uint8).reshape(-1, 4).T.tobytes()
        blocks = [plain[a : a + 100_000] for a in range(0, len(plain), 100_000)]
        packed = b"\x28\xb5\x2f\xfd\xe0" + struct.pack("<Q", len(plain)) + b"".join(struct.pack("<I", int(k == len(blocks) - 1) | len(b) << 3)[:3] + b for k, b in enumerate(blocks))
        self.frames.append((len(self.frames) + 1, 60.0 * minute, kind, len(self.data), _SCANS, int(scan.size), *_WARM, 1, 1))
        self.data += struct.pack("<II", len(packed) + 8, _SCANS) + packed
        return len(self.frames)

    def close(self, meta: dict | None = None, mass: dict | None = None, **tables: pd.DataFrame) -> Path:
        (self.path / "analysis.tdf_bin").write_bytes(bytes(self.data))
        with sqlite3.connect(self.path / "analysis.tdf") as db:
            pd.DataFrame(self.frames, columns=["Id", "Time", "MsMsType", "TimsId", "NumScans", "NumPeaks", "T1", "T2", "MzCalibration", "TimsCalibration"]).to_sql("Frames", db, index=False)
            tables |= {"MzCalibration": pd.DataFrame([{"Id": 1, "ModelType": 1, **_MASS, **(mass or {})}]), "TimsCalibration": pd.DataFrame([{"Id": 1, "ModelType": 2, **_MOBILITY}])}
            pd.DataFrame({"TimsCompressionType": "2", "OneOverK0AcqRangeLower": "0.6", "OneOverK0AcqRangeUpper": "1.6", **(meta or {})}.items(), columns=["Key", "Value"]).to_sql("GlobalMetadata", db, index=False)
            for name, table in tables.items():
                table.to_sql(name, db, index=False)
        db.close()
        return self.path


_WINDOWS = pd.DataFrame(                                # dia-PASEF: two groups of two windows
    [(1, 100, 430, 900.0, 200.0), (1, 430, 860, 500.0, 200.0), (2, 100, 430, 1100.0, 200.0), (2, 430, 860, 700.0, 200.0)],
    columns=["WindowGroup", "ScanNumBegin", "ScanNumEnd", "IsolationMz", "IsolationWidth"],
)


def _peaks(run, k: int) -> pd.DataFrame:
    mz, signal = run.spectrum_peaks(k)
    return pd.DataFrame({"mz": np.asarray(mz), "signal": np.asarray(signal), "mobility": np.asarray(run.spectrum_mobility(k))})


def test_the_points_of_an_ion_become_one_peak(tmp_path: Path) -> None:
    rng = np.random.default_rng(1)
    d = _Folder(tmp_path / "a.d")
    ions = [(450.25, 0.85), (450.25, 0.95), (451.2533, 0.85), (799.4, 1.1), (1200.7, 1.25)]      # the first two differ only in mobility
    amount = [40_000.0, 20_000.0, 30_000.0, 8_000.0, 80_000.0]
    d.add(0.1, 0, [_ions(rng, np.array([mz]), k0, np.array([a])) for (mz, k0), a in zip(ions, amount)] + [np.array([[300, int(_bin(np.array(600.0))), 30]])])      # and a lone point
    fragment = [_ions(rng, np.array([500.3]), 0.85, np.array([30_000.0])), np.array([[500, int(_bin(np.array(620.0))), 30]])]
    windows = pd.DataFrame({"Frame": [d.add(0.11, 9, fragment)], "WindowGroup": [1]})
    folder = d.close(DiaFrameMsMsWindows=_WINDOWS, DiaFrameMsMsInfo=windows)
    assert is_tims(folder) and not is_tims(tmp_path)
    run = read_tims(ext, folder, 2)
    meta = run.metadata()
    assert run.has_mobility and list(meta["ms_level"]) == [1, 2, 2]
    survey = _peaks(run, 0)
    assert len(survey) == len(ions)                                                             # a survey frame shows every ion in full: the lone point is left out
    for (mz, k0), a in zip(ions, amount):
        near = survey[(survey.mz / mz - 1).abs().mul(1e6).lt(3) & (survey.mobility - k0).abs().lt(0.03)]
        assert len(near) == 1
        assert abs(near.mz.iloc[0] / mz - 1) < 1.5e-6 and abs(near.mobility.iloc[0] - k0) < 0.004 and near.signal.iloc[0] == pytest.approx(a, rel=0.15)
    low = _peaks(run, 1)
    assert meta["iso_lower"][1] == 400.0 and meta["iso_upper"][1] == 600.0 and meta["rt_min"][1] == pytest.approx(0.11)
    assert [float(_scan(meta[k][1])) for k in ("mobility_hi", "mobility_lo")] == pytest.approx([430.0, 860.0], abs=0.1)
    assert abs(low.mz[low.signal.idxmax()] / 500.3 - 1) < 1.5e-6 and (low.mz - 620.0).abs().min() < 0.02        # of fragments every point counts
    assert low.signal.sum() == pytest.approx(sum(f[:, 2].sum() for f in fragment)) and len(_peaks(run, 2)) == 0
    assert 0.8 < float(run.mobility_peak) / (9 * 1.0 / _SCANS) < 1.8                             # points of a strong ion fill the flanks of its peak, too


def test_the_frames_of_a_precursor_become_one_spectrum(tmp_path: Path) -> None:
    rng = np.random.default_rng(2)
    d = _Folder(tmp_path / "a.d")
    survey = d.add(0.1, 0, [_ions(rng, np.array([600.3, 600.8]), 1.0, np.array([20_000.0, 15_000.0]))])
    fragments = np.array([300.2, 450.3, 800.4])
    amount = np.array([4_000.0, 2_000.0, 1_000.0])
    from_, to = int(_scan(np.array(1.0))) - 15, int(_scan(np.array(1.0))) + 15
    frames = [d.add(0.1 + 0.002 * k, 8, [_ions(rng, fragments, 1.0, amount), _ions(rng, np.array([500.5]), 0.7, np.array([9_000.0]))]) for k in (1, 2, 3)]
    folder = d.close(
        PasefFrameMsMsInfo=pd.DataFrame({"Frame": frames, "ScanNumBegin": from_, "ScanNumEnd": to, "IsolationMz": 600.5, "IsolationWidth": 2.0, "CollisionEnergy": 30.0, "Precursor": 1}),
        Precursors=pd.DataFrame({"Id": [1], "LargestPeakMz": [600.3], "AverageMz": [600.5], "MonoisotopicMz": [600.3], "Charge": [2], "ScanNumber": [0.5 * (from_ + to)], "Intensity": [1e4], "Parent": [survey]}),
    )
    run = read_tims(ext, folder, 2)
    meta = run.metadata()
    assert list(meta["ms_level"]) == [1, 2] and meta["precursor_mz"][1] == 600.3 and meta["precursor_charge"][1] == 2 and meta["rt_min"][1] == pytest.approx(0.104)
    got = _peaks(run, 1)
    for mz, a in zip(fragments, amount):
        near = got[(got.mz / mz - 1).abs() < 15e-6]
        assert near.signal.sum() == pytest.approx(3 * a * 0.9, rel=0.2)                         # 30 scans hold nine tenths of a peak
        assert abs(np.average(near.mz, weights=near.signal) / mz - 1) < 2e-6
    assert not ((got.mz - 500.5).abs() < 0.05).any()                                            # what flies at another mobility was not isolated


def test_unknown_recordings_are_refused(tmp_path: Path) -> None:
    d = _Folder(tmp_path / "old.d")
    d.add(0.1, 0, [_ions(np.random.default_rng(0), np.array([500.0]), 1.0, np.array([1e4]))])
    with pytest.raises(ValueError, match="old kind"):
        read_tims(ext, d.close(meta={"TimsCompressionType": "1"}))
    d = _Folder(tmp_path / "new.d")
    d.add(0.1, 0, [_ions(np.random.default_rng(0), np.array([500.0]), 1.0, np.array([1e4]))])
    with pytest.raises(ValueError, match="calibration"):
        read_tims(ext, d.close(mass={"ModelType": 9}))
    d = _Folder(tmp_path / "diagonal.d")
    d.add(0.1, 9, [])
    steps = np.arange(100, 800, 2)
    windows = pd.DataFrame({"WindowGroup": 1, "ScanNumBegin": steps, "ScanNumEnd": steps + 2, "IsolationMz": 1000.0 - 0.8 * (steps - 100), "IsolationWidth": 25.0})
    with pytest.raises(ValueError, match="diagonal"):
        read_tims(ext, d.close(DiaFrameMsMsWindows=windows, DiaFrameMsMsInfo=pd.DataFrame({"Frame": [1], "WindowGroup": [1]})))


def _mobility_of(rng: np.random.Generator, mass: np.ndarray, charge: np.ndarray) -> np.ndarray:
    return np.where(charge == 2, 0.0146, 0.0172) * mass ** (2 / 3) / charge * rng.normal(1.0, 0.01, mass.size)


def _record(folder: Path, rng: np.random.Generator, rows: list[tuple], there: range, time: np.ndarray, k0: np.ndarray, amount: np.ndarray, mode: str, cycles: int) -> Path:
    """A run with the peptides `there` of `rows` (sequence, charge, m/z and shares of its fragments, m/z)."""
    charge, mono = np.array([r[1] for r in rows]), np.array([r[4] for r in rows])
    windows = _WINDOWS.assign(ScanNumBegin=[60, 380, 60, 380], ScanNumEnd=[380, 860, 380, 860], IsolationMz=[600.0, 600.0, 1000.0, 1000.0], IsolationWidth=400.0)
    d, info, pasef, precursors, scan, minute = _Folder(folder), [], [], [], _scan(k0), 0.0

    def noise(first: int, last: int, n: int) -> np.ndarray:
        return np.column_stack([rng.integers(first, last, n), rng.integers(20_000, 380_000, n), rng.integers(20, 60, n)])

    for c in range(cycles):
        here = [i for i in there if abs(c - time[i]) < 5]
        level = {i: amount[i] * np.exp(-0.5 * ((c - time[i]) / 1.4) ** 2) for i in here}
        envelopes = [_ions(rng, mono[i] + np.arange(3) * C13 / charge[i], k0[i], level[i] * np.array([1.0, 0.8, 0.4])) for i in here]
        survey = d.add(minute, 0, [*envelopes, noise(0, _SCANS, 600)])
        minute += 0.01
        for group in (1, 2) if mode == "dia" else ():
            points = [noise(0, _SCANS, 1500)]
            for w in windows[windows.WindowGroup == group].itertuples():
                for i in here:
                    if abs(mono[i] - w.IsolationMz) < 200.0:
                        p = _ions(rng, rows[i][2], k0[i], 1.5 * level[i] * rows[i][3])
                        points.append(p[(p[:, 0] >= w.ScanNumBegin) & (p[:, 0] < w.ScanNumEnd)])
            info.append((d.add(minute, 9, points), group))
            minute += 0.01
        for i in here if mode == "dda" else ():
            if abs(c - time[i]) < 1:
                a, b = int(scan[i]) - 14, int(scan[i]) + 14
                precursors.append((len(precursors) + 1, mono[i], mono[i] + 0.3, mono[i], int(charge[i]), float(scan[i]), float(level[i]), survey))
                pasef.append((d.add(minute, 8, [_ions(rng, rows[i][2], k0[i], 3.0 * level[i] * rows[i][3]), noise(a, b, 60)]), a, b, mono[i] + 0.3, 2.0, 30.0, len(precursors)))
                minute += 0.0005
    if mode == "dia":
        return d.close(DiaFrameMsMsWindows=windows, DiaFrameMsMsInfo=pd.DataFrame(info, columns=["Frame", "WindowGroup"]))
    return d.close(
        PasefFrameMsMsInfo=pd.DataFrame(pasef, columns=["Frame", "ScanNumBegin", "ScanNumEnd", "IsolationMz", "IsolationWidth", "CollisionEnergy", "Precursor"]),
        Precursors=pd.DataFrame(precursors, columns=["Id", "LargestPeakMz", "AverageMz", "MonoisotopicMz", "Charge", "ScanNumber", "Intensity", "Parent"]),
    )


def _experiment(path: Path, seed: int, present: int = 160, absent: int = 480, mode: str = "dia", cycles: int = 70) -> dict:
    """A run with peptides of known mobility, and a library that lists three times as many others. `second` is a run with the first half of the peptides, at
    mobilities that are higher by 0.012, half a minute later and twice as much of them."""
    rng = np.random.default_rng(seed)
    rows = []
    for p in _peptides(rng, 4 * (present + absent)):
        z = 3 if len(p) > 14 else 2
        mz, share, mono = _fragments(p, z)
        if 420.0 <= mono <= 1180.0 and len(p) >= 8:
            rows.append((p, z, mz, share, mono))
        if len(rows) == present + absent:
            break
    charge = np.array([r[1] for r in rows])
    k0 = _mobility_of(rng, (np.array([r[4] for r in rows]) - PROTON) * charge, charge)
    time, amount = rng.uniform(4, cycles - 4, len(rows)), rng.lognormal(np.log(30_000), 0.6, len(rows))
    run = _record(path / f"{mode}_{seed}.d", rng, rows, range(present), time, k0, amount, mode, cycles)
    second = _record(path / f"{mode}_{seed}_second.d", rng, rows, range(present // 2), 0.97 * time + 1.0, k0 + 0.012, 2.0 * amount, mode, cycles)
    listed = []
    for i, (p, z, mz, share, m) in enumerate(rows):
        n, before = len(p), np.cumsum([MASS[a] for a in p])
        every = np.concatenate([before[-1] - before[:-1] + WATER + PROTON, before[:-1] + PROTON])
        for j in np.argsort(-share)[:10]:
            k = int(np.argmin(np.abs(every - mz[j])))
            ion = ("y", n - 1 - k) if k < n - 1 else ("b", k - n + 2)
            listed.append((m, mz[j], share[j], 2.0 * time[i] + 5.0, z, p, p, f"sp|P{i:05d}|X", *ion, 1, round(float(k0[i]), 4)))
    library = pd.DataFrame(listed, columns=["PrecursorMz", "ProductMz", "LibraryIntensity", "NormalizedRetentionTime", "PrecursorCharge", "ModifiedPeptideSequence", "PeptideSequence", "ProteinId", "FragmentType", "FragmentSeriesNumber", "FragmentCharge", "PrecursorIonMobility"])
    library.to_csv(path / f"{mode}_{seed}.tsv", sep="\t", index=False)
    library.drop(columns="PrecursorIonMobility").to_csv(path / f"{mode}_{seed}_plain.tsv", sep="\t", index=False)
    return {"run": run, "second": second, "library": path / f"{mode}_{seed}.tsv", "plain": path / f"{mode}_{seed}_plain.tsv", "present": {r[0]: k for r, k in zip(rows[:present], k0)}, "peptides": [r[0] for r in rows]}


def _found(result: cupella.CupellaResult, q: str = "precursor_q") -> pd.DataFrame:
    return result.psms[result.psms["is_target"] & (result.psms[q] <= 0.01)].drop_duplicates("sequence")


@pytest.fixture(scope="module")
def dia(tmp_path_factory: pytest.TempPathFactory) -> dict:
    return _experiment(tmp_path_factory.mktemp("tims"), 1)


@pytest.mark.parametrize("library", ["library", "plain"])
def test_dia_pasef_is_searched_with_a_library(dia: dict, library: str) -> None:
    """With the mobilities of the library, and with mobilities that the run teaches."""
    result = cupella.search(dia["run"], library=dia[library], threads=2)
    found = _found(result)
    right = found["sequence"].isin(set(dia["present"]))
    assert right.sum() >= 0.8 * len(dia["present"]) and (~right).sum() <= 3
    truth = found.loc[right, "sequence"].map(dia["present"])
    assert (found.loc[right, "ion_mobility"] - truth).abs().median() < 0.004 and (found.loc[right, "ion_mobility"] - truth).abs().max() < 0.05


def test_dia_pasef_makes_its_own_library(dia: dict, tmp_path: Path) -> None:
    result = cupella.search(dia["run"], fasta=_fasta(tmp_path / "all.fasta", dia["peptides"]), threads=2)
    found = _found(result)
    right = found["sequence"].isin(set(dia["present"]))
    assert right.sum() >= 0.6 * len(dia["present"]) and (~right).sum() <= 3
    # The library keeps the mobilities it has learned, and serves the next run.
    file = result.export_own_library(tmp_path / "own.tsv")
    listed = pd.read_csv(file, sep="\t").drop_duplicates(["ModifiedPeptideSequence", "PrecursorCharge"])
    target = np.flatnonzero(result.own_library.decoy_rank == 0)
    held = pd.Series(result.own_library.mobility[target], index=pd.MultiIndex.from_arrays([[result.own_library.mod_seq[i] for i in target], result.own_library.charge[target]]))
    assert np.allclose(held.loc[pd.MultiIndex.from_frame(listed[["ModifiedPeptideSequence", "PrecursorCharge"]])], listed["PrecursorIonMobility"], atol=1e-5)
    again = _found(cupella.search(dia["run"], library=file, threads=2))
    right = again["sequence"].isin(set(dia["present"]))
    assert right.sum() >= 0.6 * len(dia["present"]) and (~right).sum() <= 3


def test_the_ion_of_a_single_residue_is_left_out(dia: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every peptide that ends in K shows the same first y ion, so an absent one would match more fragments than its decoys do."""
    lines = dia["library"].read_text(encoding="utf-8").splitlines()
    hdr = lines[0].split("\t")
    col_fn = hdr.index("FragmentSeriesNumber")
    kept = [lines[0]] + [ln for ln in lines[1:] if int(ln.split("\t")[col_fn]) > 1]
    assert len(lines) - len(kept) > 100
    (tmp_path / "without.tsv").write_text("\n".join(kept) + "\n", encoding="utf-8")
    want = load_tsv_library(tmp_path / "without.tsv")
    for fast in (True, False):
        if not fast:
            monkeypatch.setattr(ext, "load_tsv_library_mmap", lambda *a, **k: None)
        got = load_tsv_library(dia["library"])
        assert got.pep_seq == want.pep_seq and all(np.array_equal(getattr(got, k), getattr(want, k)) for k in ("frag_offsets", "frag_mz", "frag_int", "precursor_mz", "mobility"))


def test_dda_pasef_is_searched(tmp_path: Path) -> None:
    e = _experiment(tmp_path, 2, mode="dda")
    result = cupella.search(e["run"], fasta=_fasta(tmp_path / "all.fasta", e["peptides"]), threads=2)
    found = _found(result, "spectrum_q")
    right = found["sequence"].isin(set(e["present"]))
    assert right.sum() >= 0.8 * len(e["present"]) and (~right).sum() <= 3
    assert (found.loc[right, "ion_mobility"] - found.loc[right, "sequence"].map(e["present"])).abs().median() < 0.004


@pytest.mark.parametrize("source", ["library", "fasta"])
def test_two_runs_are_searched_together(dia: dict, tmp_path: Path, source: str) -> None:
    """The second run holds half of the peptides of the first, at other mobilities: what is not there must not be carried over."""
    names = list(dia["present"])
    result = cupella.search([dia["run"], dia["second"]], threads=2, **({"library": dia["library"]} if source == "library" else {"fasta": _fasta(tmp_path / "all.fasta", dia["peptides"])}))
    found = result.psms[result.psms["is_target"] & (result.psms["run_precursor_q"] <= 0.01)]
    for run, there, least in ((dia["run"], names, 0.6 if source == "fasta" else 0.9), (dia["second"], names[:80], 0.6 if source == "fasta" else 0.9)):
        mine = found[found["run_id"] == run.stem].drop_duplicates("sequence")
        right = mine["sequence"].isin(there)
        assert right.sum() >= least * len(there) and (~right).sum() <= 4
        moved = (mine.loc[right, "ion_mobility"] - mine.loc[right, "sequence"].map(dia["present"])).median()
        assert moved == pytest.approx(0.012 if run == dia["second"] else 0.0, abs=0.003)


def test_results_do_not_depend_on_threads(dia: dict) -> None:
    a, b = (cupella.search(dia["run"], library=dia["library"], threads=t) for t in (1, 3))
    pd.testing.assert_frame_equal(a.psms, b.psms)
    x, y = (read_tims(ext, dia["run"], t).to_dict() for t in (1, 3))
    assert all(np.array_equal(x[k], y[k]) for k in ("offsets", "mz", "intensity"))


def test_a_run_without_the_peptides_gives_no_calls(tmp_path: Path) -> None:
    """The run holds peptides that the library does not list."""
    a, b = _experiment(tmp_path, 3, absent=0), _experiment(tmp_path, 4)
    assert not set(a["present"]) & set(b["peptides"])
    assert len(_found(cupella.search(a["run"], library=b["library"], threads=2))) == 0
    assert len(_found(cupella.search(a["run"], fasta=_fasta(tmp_path / "other.fasta", b["peptides"]), threads=2))) == 0
