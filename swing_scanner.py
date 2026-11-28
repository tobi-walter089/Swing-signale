#!/usr/bin/env python3
"""Swing-Scanner v2 (Haltedauer 1-10 Tage): 14 Indikatoren, Backtest, Warnhinweise.
Schreibt results.json (fuers Dashboard) und schickt optional Top-Signale per Telegram.

pip install yfinance pandas numpy requests lxml
python swing_scanner.py              # einmal scannen
python swing_scanner.py --loop 6     # alle 6 Stunden
Eigenes Universum: universe.csv (Spalten ticker,name; Yahoo-Ticker) neben das Skript legen.
Telegram optional: TG_TOKEN und TG_CHAT_ID als Umgebungsvariablen.
Rein technische Analyse, keine Anlageberatung.
"""
import os, sys, json, time, datetime as dt
from io import StringIO
import numpy as np, pandas as pd, requests, yfinance as yf

HDR = {"User-Agent": "Mozilla/5.0"}
CRYPTO = ["BTC", "ETH", "SOL", "XRP", "ADA", "DOGE", "LTC", "DOT", "LINK", "AVAX", "BCH", "XLM", "ATOM", "UNI"]
PERIOD = "5y"        # Historie fuer Indikatoren und Backtest
HOLD = 10            # maximale Haltedauer in Handelstagen
MIN_SCORE = 25       # Signalschwelle
COST = 0.002         # Annahme: 0,2 % Kosten pro Trade (Spread + Gebuehren)
STOP_ATR, TARGET_ATR = 1.5, 3.0


# ---------- Universum & Daten ----------
def wiki(url, cols, suffix=""):
    try:
        html = requests.get(url, headers=HDR, timeout=20).text
        for t in pd.read_html(StringIO(html)):
            col = next((c for c in cols if c in t.columns), None)
            if col is None or len(t) < 20:
                continue
            nm = next((c for c in ("Security", "Company", "Name") if c in t.columns), col)
            out = []
            for tk, n in zip(t[col].astype(str), t[nm].astype(str)):
                tk = tk.strip()
                tk = (tk if "." in tk else tk + suffix) if suffix else tk.replace(".", "-")
                out.append((tk, n))
            return out
    except Exception as e:
        print("Universum-Fehler:", url, e)
    return []


def load_universe():
    if os.path.exists("universe.csv"):
        df = pd.read_csv("universe.csv")
        return [(r["ticker"], r.get("name", r["ticker"])) for _, r in df.iterrows()]
    uni = wiki("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies", ["Symbol"])
    uni += wiki("https://en.wikipedia.org/wiki/Nasdaq-100", ["Ticker"])
    uni += wiki("https://en.wikipedia.org/wiki/DAX", ["Ticker"], ".DE")
    uni += [(f"{c}-USD" if c != "UNI" else "UNI7083-USD", c) for c in CRYPTO]
    return list(dict(uni).items())


def fetch(tickers, bs=60):
    for i in range(0, len(tickers), bs):
        chunk = tickers[i:i + bs]
        try:
            data = yf.download(chunk, period=PERIOD, interval="1d", group_by="ticker",
                               progress=False, auto_adjust=True, threads=True)
        except Exception as e:
            print("Download-Fehler:", e)
            continue
        for t in chunk:
            try:
                d = (data[t] if len(chunk) > 1 else data).dropna(subset=["Close"])
                if len(d) >= 260:
                    yield t, d
            except KeyError:
                pass


# ---------- Indikatoren & Score ----------
def rsi(c, n=14):
    d = c.diff()
    g = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    l = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + g / l)


def backtest(d, score, atr):
    """Simuliert alle Signale der Historie. Einstieg: Eroeffnung am Folgetag.
    Ausstieg: Stop, Ziel oder nach HOLD Tagen. Bei Stop und Ziel am selben Tag zaehlt der Stop."""
    o, h, l, c = (d[x].values.astype(float) for x in ("Open", "High", "Low", "Close"))
    trades = {1: [], -1: []}
    i, n = 200, len(c)
    while i < n - HOLD - 1:
        s = score[i]
        if not np.isfinite(s) or abs(s) < MIN_SCORE or not np.isfinite(o[i + 1]):
            i += 1
            continue
        dr = 1 if s > 0 else -1
        entry, a = o[i + 1], atr[i]
        stop, tgt = entry - dr * STOP_ATR * a, entry + dr * TARGET_ATR * a
        out, end = c[i + HOLD], i + HOLD
        for j in range(i + 1, i + HOLD + 1):
            hit_stop = l[j] <= stop if dr == 1 else h[j] >= stop
            hit_tgt = h[j] >= tgt if dr == 1 else l[j] <= tgt
            if hit_stop:
                out, end = stop, j
                break
            if hit_tgt:
                out, end = tgt, j
                break
        trades[dr].append(dr * (out / entry - 1) - COST)
        i = end + 1  # keine ueberlappenden Trades
    return trades


def stats(rets):
    if not rets:
        return {"n": 0}
    a = np.array(rets)
    w, l = a[a > 0], a[a <= 0]
    pf = w.sum() / -l.sum() if len(l) and l.sum() < 0 else None
    return {"n": len(a), "win": round(100 * len(w) / len(a)), "avg": round(100 * a.mean(), 2),
            "pf": round(float(pf), 2) if pf else None, "worst": round(100 * a.min(), 1)}


def analyse(d):
    c, h, l, v = d["Close"], d["High"], d["Low"], d["Volume"].fillna(0)
    e9, e21 = c.ewm(span=9, adjust=False).mean(), c.ewm(span=21, adjust=False).mean()
    s50, s200 = c.rolling(50).mean(), c.rolling(200).mean()
    r14 = rsi(c)
    k = 100 * (c - l.rolling(14).min()) / (h.rolling(14).max() - l.rolling(14).min())
    dd = k.rolling(3).mean()
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    hist = macd - macd.ewm(span=9, adjust=False).mean()
    m, sd = c.rolling(20).mean(), c.rolling(20).std()
    pb = (c - (m - 2 * sd)) / (4 * sd)
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / 14, adjust=False).mean()
    up, dn = h.diff(), -l.diff()
    pdm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=c.index)
    mdm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=c.index)
    pdi = 100 * pdm.ewm(alpha=1 / 14, adjust=False).mean() / atr
    mdi = 100 * mdm.ewm(alpha=1 / 14, adjust=False).mean() / atr
    adx = (100 * (pdi - mdi).abs() / (pdi + mdi)).ewm(alpha=1 / 14, adjust=False).mean()
    tp = (h + l + c) / 3
    cci = (tp - tp.rolling(20).mean()) / (0.015 * tp.rolling(20).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True))
    obv = (np.sign(c.diff()) * v).cumsum()
    obv_up = obv > obv.ewm(span=10).mean()
    vr = v / v.rolling(20).mean()
    hi20, lo20 = h.rolling(20).max().shift(1), l.rolling(20).min().shift(1)
    r5 = c / c.shift(5) - 1
    near_high = c > 0.95 * c.rolling(252).max()
    dv = (c * v).rolling(20).mean()
    X = lambda s: float(s.iloc[-1])

    C = {}
    def add(key, val, w, label):
        C[key] = (pd.Series(val, index=c.index, dtype=float), w, label)
    add("ema", np.where(e9 > e21, 1, -1), 1, lambda: "EMA9 über EMA21" if X(e9) > X(e21) else "EMA9 unter EMA21")
    add("s50", np.where(c > s50, 1, -1), 1, lambda: "Kurs über SMA50" if X(c) > X(s50) else "Kurs unter SMA50")
    add("s200", np.where(c > s200, 1, -1), 0.7, lambda: "Kurs über SMA200" if X(c) > X(s200) else "Kurs unter SMA200")
    add("adx", np.where(adx > 25, np.where(pdi > mdi, 1, -1), 0), 1.5,
        lambda: f"ADX {X(adx):.0f}: starker {'Aufwärts' if X(pdi) > X(mdi) else 'Abwärts'}trend")
    add("rsi", np.select([r14 < 30, r14 < 40, r14 > 70, r14 > 60], [1, 0.5, -1, -0.5], 0), 1.5, lambda: f"RSI {X(r14):.0f}")
    add("macd", np.where((hist > 0) & (hist > hist.shift()), 1, np.where((hist < 0) & (hist < hist.shift()), -1, 0)), 1.2,
        lambda: "MACD-Histogramm steigt" if X(hist) > 0 else "MACD-Histogramm fällt")
    add("stoch", np.where((k < 25) & (k > dd), 1, np.where((k > 75) & (k < dd), -1, 0)), 1.2,
        lambda: "Stochastik dreht aus überverkauft" if X(k) < 50 else "Stochastik dreht aus überkauft")
    add("cci", np.select([cci < -100, cci > 100], [0.5, -0.5], 0), 0.8, lambda: f"CCI {X(cci):.0f}")
    add("bb", np.select([pb < 0.05, pb > 0.95], [1, -1], 0), 1.2,
        lambda: "Kurs am unteren Bollinger-Band" if X(pb) < 0.5 else "Kurs am oberen Bollinger-Band")
    add("obv", np.where(obv_up, 0.5, -0.5), 0.8, lambda: "OBV bestätigt (Geldzufluss)" if obv_up.iloc[-1] else "OBV schwach (Geldabfluss)")
    add("vol", np.where(vr > 1.5, np.where(c > c.shift(), 1, -1), 0), 1,
        lambda: f"Volumenspitze {X(vr):.1f}x " + ("bei Anstieg" if c.iloc[-1] > c.iloc[-2] else "bei Rückgang"))
    add("brk", np.select([c > hi20, c < lo20], [1, -1], 0), 1.5,
        lambda: "Ausbruch über 20-Tage-Hoch" if X(c) > X(hi20) else "Bruch des 20-Tage-Tiefs")
    add("roc", np.select([r5 > 0.04, r5 < -0.04], [0.5, -0.5], 0), 0.6, lambda: f"5-Tage-Momentum {X(r5) * 100:+.1f}%")
    add("hi52", np.where(near_high, 0.5, 0), 0.5, lambda: "Nähe 52-Wochen-Hoch")

    sw = sum(w for _, w, _ in C.values())
    score = (sum(s * w for s, w, _ in C.values()) / sw * 100).where(s200.notna())

    P, R, AT, S = X(c), X(r14), X(atr), X(score)
    if not all(np.isfinite([P, R, AT, S, X(adx), X(k), X(cci), X(pb)])) or not X(dv) >= 1e6:
        return None, None
    sig = "KAUFEN" if S >= MIN_SCORE else "VERKAUFEN" if S <= -MIN_SCORE else "HALTEN"
    dr = 1 if S >= 0 else -1
    top = [lb() for key, (s, w, lb) in sorted(C.items(), key=lambda kv: -abs(kv[1][0].iloc[-1] * kv[1][1]))
           if s.iloc[-1] != 0][:4]

    trades = backtest(d, score.values, atr.values)
    bt = stats(trades[dr])
    chg1d = (P / float(c.iloc[-2]) - 1) * 100

    W = []
    if abs(chg1d) > 7:
        W.append(f"Gestern {chg1d:+.1f} %: Kurssprung, Signal besonders kritisch prüfen")
    if AT / P * 100 > 5:
        W.append(f"Hohe Schwankung (ATR {AT / P * 100:.1f} % pro Tag), Stop kann schnell greifen")
    if X(dv) < 5e6:
        W.append("Geringes Handelsvolumen, größere Spreads möglich")
    if sig == "KAUFEN" and P < X(s200):
        W.append("Kaufsignal gegen den Langfristtrend (unter SMA200)")
    if sig == "VERKAUFEN" and P > X(s200):
        W.append("Verkaufssignal gegen den Langfristtrend (über SMA200)")
    if sig == "KAUFEN" and R > 70:
        W.append("RSI überkauft, Rücksetzer möglich")
    if sig == "VERKAUFEN" and R < 30:
        W.append("RSI überverkauft, Erholung möglich")
    if sig != "HALTEN":
        if bt["n"] < 8:
            W.append(f"Backtest: nur {bt['n']} vergleichbare Signale, kaum aussagekräftig")
        elif bt["avg"] < 0:
            W.append("Backtest: Signale dieser Art waren bei diesem Wert im Schnitt Verlustgeschäfte")

    res = dict(price=P, chg1d=round(chg1d, 2), chg5d=round(X(r5) * 100, 2), score=int(round(S)), signal=sig,
               rsi=int(round(R)), adx=int(round(X(adx))), stoch=int(round(X(k))), cci=int(round(X(cci))),
               bbpb=round(X(pb), 2), atr_pct=round(AT / P * 100, 2), volx=round(float(X(vr)) if np.isfinite(X(vr)) else 0, 1),
               reasons=top, stop=P - dr * STOP_ATR * AT, target=P + dr * TARGET_ATR * AT,
               bt=bt, warnings=W)
    return res, trades


EUR_SUFFIX = (".DE", ".PA", ".AS", ".MI", ".MC", ".F", ".BR", ".HE", ".VI", ".LS", ".IR")


def currency(t):
    if "." not in t:
        return "USD"          # US-Aktien und Krypto (-USD)
    return "EUR" if t.endswith(EUR_SUFFIX) else ""


def eur_per_usd():
    try:
        d = yf.download("EURUSD=X", period="5d", progress=False, auto_adjust=True)
        return 1 / float(d["Close"].squeeze().dropna().iloc[-1])
    except Exception as e:
        print("Wechselkurs-Fehler, Kurse bleiben in USD:", e)
        return None


def earnings_warning(t):
    try:
        cal = yf.Ticker(t).calendar
        for x in (cal.get("Earnings Date") if isinstance(cal, dict) else None) or []:
            days = (pd.Timestamp(x).date() - dt.date.today()).days
            if 0 <= days <= HOLD + 2:
                return f"Quartalszahlen am {pd.Timestamp(x):%d.%m.%Y} (in {days} Tagen): Kurssprung über Nacht möglich"
    except Exception:
        pass
    return None


def notify(text):
    print(text)
    tok, chat = os.getenv("TG_TOKEN"), os.getenv("TG_CHAT_ID")
    if tok and chat:
        try:
            requests.post(f"https://api.telegram.org/bot{tok}/sendMessage", data={"chat_id": chat, "text": text[:4000]}, timeout=15)
        except requests.RequestException as e:
            print("Telegram-Fehler:", e)


def run():
    names = dict(load_universe())
    fx = eur_per_usd()
    print(f"Wechselkurs: 1 USD = {fx:.4f} EUR" if fx else "Kein Wechselkurs, USD-Werte bleiben in USD")
    print(f"Scanne {len(names)} Instrumente ...")
    items, allt = [], {1: [], -1: []}
    for t, d in fetch(list(names)):
        try:
            r, tr = analyse(d)
        except Exception as e:
            print("Fehler", t, e)
            continue
        if r:
            r.update(ticker=t, name=names[t], type="Krypto" if t.endswith("-USD") else "Aktie")
            cur, f = currency(t), 1.0
            if cur == "USD" and fx:
                cur, f = "EUR", fx
            nd = 2 if r["price"] * f >= 10 else 4
            for k_ in ("price", "stop", "target"):
                r[k_] = round(r[k_] * f, nd)
            r["cur"] = cur
            if r["type"] == "Krypto":
                r["warnings"].append("Krypto: sehr volatil; Verfügbarkeit und Kosten bei Trade Republic prüfen")
            items.append(r)
            for dr in (1, -1):
                allt[dr] += tr[dr]
    items.sort(key=lambda i: -abs(i["score"]))
    print("Prüfe Quartalszahlen der stärksten Signale ...")
    for i in [x for x in items if x["signal"] != "HALTEN" and x["type"] == "Aktie"][:80]:
        w = earnings_warning(i["ticker"])
        if w:
            i["warnings"].insert(0, w)
    out = {
        "generated": dt.datetime.now().isoformat(timespec="minutes"), "count": len(items),
        "backtest": {"long": stats(allt[1]), "short": stats(allt[-1]), "assumptions": [
            f"Einstieg am nächsten Handelstag zum Eröffnungskurs, Ausstieg bei Stop ({STOP_ATR} ATR), Ziel ({TARGET_ATR} ATR) oder nach {HOLD} Handelstagen; bei gleichzeitigem Treffer zählt der Stop.",
            f"Kosten: {COST * 100:.1f} % pro Trade (Annahme für Spread und Gebühren). Steuern, Slippage und Teilausführungen sind nicht enthalten.",
            f"Historie: {PERIOD}. Pro Wert keine überlappenden Trades.",
            "Das Universum besteht aus heutigen Indexmitgliedern. Gescheiterte Firmen fehlen (Survivorship-Bias), die Ergebnisse sind tendenziell zu optimistisch.",
            "Quartalszahlen werden nur für die 80 stärksten Aktien-Signale geprüft.",
            "Vergangene Ergebnisse sind keine Garantie für die Zukunft. Keine Anlageberatung."]},
        "items": items}
    with open("results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    fmt = lambda i: (f"{i['signal']}: {i['name']} ({i['ticker']}) {i['price']} {i['cur']} | Score {i['score']:+d} | Stop {i['stop']} Ziel {i['target']}"
                     + (f" | Backtest {i['bt']['win']} % Treffer" if i["bt"]["n"] else "") + (f" | ⚠ {len(i['warnings'])}" if i["warnings"] else ""))
    buy = [i for i in items if i["signal"] == "KAUFEN"][:5]
    sell = [i for i in items if i["signal"] == "VERKAUFEN"][:5]
    notify("\n".join(map(fmt, buy + sell)) or "Keine klaren Signale.")


if __name__ == "__main__":
    if "--loop" in sys.argv:
        hrs = float(sys.argv[sys.argv.index("--loop") + 1])
        while True:
            run()
            time.sleep(hrs * 3600)
    else:
        run()
