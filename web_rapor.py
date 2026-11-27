import os
from datetime import datetime
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
import pandas as pd
import yfinance as yf
import uvicorn

app = FastAPI(title="Ydo Ruhu — Canlı Piyasa & Teknik Analiz Paneli")

# Wix Studio iframe ve harici erişimler için CORS izni
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

ENSTRUMANLAR = {
    "BIST 100": {"sembol": "XU100.IS", "kod": "XU100"},
    "USD/TRY": {"sembol": "TRY=X", "kod": "USDTRY"},
    "DXY (Dolar Endeksi)": {"sembol": "DX-Y.NYB", "kod": "DXY"},
    "Ons Altın (XAU/USD)": {"sembol": "GC=F", "kod": "ALTIN"},
    "Ons Gümüş (XAG/USD)": {"sembol": "SI=F", "kod": "GÜMÜŞ"},
    "Brent Petrol": {"sembol": "BZ=F", "kod": "BRENT"},
}


def teknik_hesapla(df: pd.DataFrame) -> dict:
    close = df["Close"]
    high = df["High"]
    low = df["Low"]
    volume = df["Volume"]

    # 55 EMA
    ema_55 = close.ewm(span=55, adjust=False).mean()

    # Ichimoku (9, 26, 52, 26)
    tenkan_sen = (high.rolling(window=9).max() + low.rolling(window=9).min()) / 2
    kijun_sen = (high.rolling(window=26).max() + low.rolling(window=26).min()) / 2
    senkou_span_a = ((tenkan_sen + kijun_sen) / 2).shift(26)
    senkou_span_b = (
        (high.rolling(window=52).max() + low.rolling(window=52).min()) / 2
    ).shift(26)

    # MACD (12, 26, 9)
    ema_12 = close.ewm(span=12, adjust=False).mean()
    ema_26 = close.ewm(span=26, adjust=False).mean()
    macd_hatti = ema_12 - ema_26
    sinyal_hatti = macd_hatti.ewm(span=9, adjust=False).mean()
    macd_hist = macd_hatti - sinyal_hatti

    son_macd = float(macd_hatti.iloc[-1])
    son_sinyal = float(sinyal_hatti.iloc[-1])
    son_hist = float(macd_hist.iloc[-1])

    if son_macd > son_sinyal and son_hist > 0:
        macd_sinyal = "AL"
        macd_metin = f"AL ({son_macd:.3f} > {son_sinyal:.3f})"
    elif son_macd < son_sinyal and son_hist < 0:
        macd_sinyal = "SAT"
        macd_metin = f"SAT ({son_macd:.3f} < {son_sinyal:.3f})"
    else:
        macd_sinyal = "NÖTR"
        macd_metin = f"NÖTR ({son_macd:.3f})"

    # Hacim
    son_hacim = float(volume.iloc[-1]) if not pd.isna(volume.iloc[-1]) else 0.0
    ort_hacim_20 = float(volume.rolling(window=20).mean().iloc[-1])
    if son_hacim > 0 and ort_hacim_20 > 0:
        hacim_fark = ((son_hacim - ort_hacim_20) / ort_hacim_20) * 100
        hacim_metin = f"{int(son_hacim):,} (%{hacim_fark:+.1f})"
    else:
        hacim_metin = "Spot / Endeks"

    son_fiyat = float(close.iloc[-1])
    onceki_fiyat = float(close.iloc[-2])
    degisim_yuzde = ((son_fiyat - onceki_fiyat) / onceki_fiyat) * 100

    son_ema55 = float(ema_55.iloc[-1])
    bulut_ust = float(max(senkou_span_a.iloc[-1], senkou_span_b.iloc[-1]))
    bulut_alt = float(min(senkou_span_a.iloc[-1], senkou_span_b.iloc[-1]))
    bulut_orta = (bulut_ust + bulut_alt) / 2

    ema_uzaklik = ((son_fiyat - son_ema55) / son_ema55) * 100
    bulut_uzaklik = ((son_fiyat - bulut_orta) / bulut_orta) * 100

    if son_fiyat > bulut_ust and son_fiyat > son_ema55:
        trend = "GÜÇLÜ YÜKSELİŞ"
        trend_detay = "Bulut & 55 EMA Üstü"
        trend_yon = "up"
    elif son_fiyat < bulut_alt and son_fiyat < son_ema55:
        trend = "GÜÇLÜ DÜŞÜŞ"
        trend_detay = "Bulut & 55 EMA Altı"
        trend_yon = "down"
    else:
        trend = "KARARSIZ / SIKIŞMA"
        trend_detay = "Bulut - EMA Arası"
        trend_yon = "neutral"

    return {
        "fiyat": round(son_fiyat, 4),
        "degisim": round(degisim_yuzde, 2),
        "ema55": round(son_ema55, 4),
        "bulut_ust": round(bulut_ust, 2),
        "bulut_alt": round(bulut_alt, 2),
        "ema_uzaklik": round(ema_uzaklik, 2),
        "bulut_uzaklik": round(bulut_uzaklik, 2),
        "macd_sinyal": macd_sinyal,
        "macd_metin": macd_metin,
        "hacim": hacim_metin,
        "trend": trend,
        "trend_detay": trend_detay,
        "trend_yon": trend_yon,
    }


@app.get("/api/piyasa-verileri")
def piyasa_verileri():
    sonuclar = []
    ham_veriler = {}

    for ad, bilgi in ENSTRUMANLAR.items():
        veri = yf.download(
            bilgi["sembol"], period="1y", interval="1d", progress=False, auto_adjust=False
        )
        if isinstance(veri.columns, pd.MultiIndex):
            veri.columns = veri.columns.get_level_values(0)
        veri = veri.dropna()
        if veri.empty or len(veri) < 80:
            continue
        ham_veriler[bilgi["kod"]] = veri
        analiz = teknik_hesapla(veri)
        analiz["ad"] = ad
        analiz["kod"] = bilgi["kod"]
        sonuclar.append(analiz)

    # Gram Altın ve Gram Gümüş (TL) Türetilmiş Hesaplama
    if "USDTRY" in ham_veriler and "ALTIN" in ham_veriler:
        ortak_idx = ham_veriler["USDTRY"].index.intersection(ham_veriler["ALTIN"].index)
        gram_altin_df = pd.DataFrame(index=ortak_idx)
        for col in ["Open", "High", "Low", "Close"]:
            gram_altin_df[col] = (ham_veriler["ALTIN"].loc[ortak_idx, col] / 31.1035) * ham_veriler["USDTRY"].loc[ortak_idx, col]
        gram_altin_df["Volume"] = 0
        ga_analiz = teknik_hesapla(gram_altin_df)
        ga_analiz["ad"] = "Gram Altın (TL)"
        ga_analiz["kod"] = "GR-ALTIN"
        sonuclar.append(ga_analiz)

    if "USDTRY" in ham_veriler and "GÜMÜŞ" in ham_veriler:
        ortak_idx = ham_veriler["USDTRY"].index.intersection(ham_veriler["GÜMÜŞ"].index)
        gram_gumus_df = pd.DataFrame(index=ortak_idx)
        for col in ["Open", "High", "Low", "Close"]:
            gram_gumus_df[col] = (ham_veriler["GÜMÜŞ"].loc[ortak_idx, col] / 31.1035) * ham_veriler["USDTRY"].loc[ortak_idx, col]
        gram_gumus_df["Volume"] = 0
        gg_analiz = teknik_hesapla(gram_gumus_df)
        gg_analiz["ad"] = "Gram Gümüş (TL)"
        gg_analiz["kod"] = "GR-GÜMÜŞ"
        sonuclar.append(gg_analiz)

    return JSONResponse({
        "guncelleme": datetime.now().strftime("%d.%m.%Y %H:%M:%S"),
        "veriler": sonuclar,
    })


HTML_SAYFA = """
<!DOCTYPE html>
<html lang="tr">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Ydo Ruhu — Canlı Piyasa & Teknik Analiz Paneli</title>
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <style>
        :root {
            --bg: #061d33;
            --card: #0c2b4a;
            --border: #1e4268;
            --text: #f8fafc;
            --muted: #94a3b8;
            --green: #10b981;
            --green-bg: rgba(16, 185, 129, 0.16);
            --red: #ef4444;
            --red-bg: rgba(239, 68, 68, 0.16);
            --amber: #f59e0b;
        }
        * { box-sizing: border-box; margin: 0; padding: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
        body { background-color: var(--bg); color: var(--text); padding: 20px; }
        .container { max-width: 1360px; margin: 0 auto; }
        
        /* Üst Bar */
        header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 22px; padding-bottom: 16px; border-bottom: 1px solid var(--border); flex-wrap: wrap; gap: 12px; }
        header h1 { font-family: Georgia, "Times New Roman", serif; font-size: 1.55rem; font-weight: 700; color: #ffffff; }
        header p { color: var(--muted); font-size: 0.85rem; margin-top: 4px; }
        .controls { display: flex; align-items: center; gap: 12px; }
        .badge-live { display: flex; align-items: center; gap: 6px; background: var(--card); border: 1px solid var(--border); padding: 6px 12px; border-radius: 20px; font-size: 0.8rem; color: var(--muted); }
        .dot { width: 8px; height: 8px; background: var(--green); border-radius: 50%; animation: pulse 2s infinite; }
        @keyframes pulse { 0% { opacity: 1; } 50% { opacity: 0.3; } 100% { opacity: 1; } }
        button { background: #3b82f6; color: white; border: none; padding: 8px 16px; border-radius: 8px; font-weight: 600; cursor: pointer; font-size: 0.85rem; transition: 0.2s; }
        button:hover { background: #2563eb; }

        /* Üst Fiyat Kartları */
        .cards-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 14px; margin-bottom: 22px; }
        .card { background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 16px; transition: transform 0.2s; }
        .card:hover { transform: translateY(-2px); border-color: #3b82f6; }
        .card-header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px; }
        .card-title { font-size: 0.85rem; color: #cbd5e1; font-weight: 600; }
        .card-pill { font-size: 0.75rem; font-weight: 700; padding: 3px 8px; border-radius: 6px; }
        .up { color: var(--green); background: var(--green-bg); }
        .down { color: var(--red); background: var(--red-bg); }
        .card-price { font-size: 1.55rem; font-weight: 700; margin-bottom: 10px; letter-spacing: -0.02em; }
        .card-meta { display: flex; justify-content: space-between; font-size: 0.78rem; color: var(--muted); border-top: 1px solid var(--border); padding-top: 8px; }

        /* Orta Grafik Alanı */
        .charts-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 18px; margin-bottom: 22px; }
        @media (max-width: 900px) { .charts-grid { grid-template-columns: 1fr; } }
        .panel { background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 18px; }
        .panel h2 { font-family: Georgia, "Times New Roman", serif; font-size: 1.05rem; font-weight: 600; margin-bottom: 14px; color: #ffffff; }
        .chart-box { position: relative; height: 260px; width: 100%; }

        /* Alt Rapor Tablosu */
        .table-wrapper { overflow-x: auto; }
        table { width: 100%; border-collapse: collapse; text-align: left; font-size: 0.86rem; }
        th { background: #061d33; color: #cbd5e1; font-weight: 600; padding: 12px 14px; border-bottom: 1px solid var(--border); }
        td { padding: 13px 14px; border-bottom: 1px solid var(--border); }
        tr:hover td { background: rgba(255,255,255,0.03); }
        .status-badge { padding: 4px 10px; border-radius: 6px; font-weight: 600; font-size: 0.76rem; display: inline-block; }
        .neutral { color: var(--amber); background: rgba(245, 158, 11, 0.16); }
    </style>
</head>
<body>
<div class="container">
    <header>
        <div>
            <h1>Ydo Ruhu — Piyasa & Teknik Analiz Monitörü</h1>
            <p>BIST 100 • Döviz • Kıymetli Madenler | 55 EMA • Ichimoku (9,26,52,26) • MACD (12,26,9)</p>
        </div>
        <div class="controls">
            <div class="badge-live">
                <span class="dot"></span>
                <span id="son-guncelleme">Veriler çekiliyor...</span>
                <span>(Yenileme: <b id="sayac">60</b>s)</span>
            </div>
            <button onclick="verileriGetir()">Şimdi Yenile</button>
        </div>
    </header>

    <!-- 1. BÖLÜM: ANLIK FİYAT KARTLARI -->
    <section class="cards-grid" id="kartlar-alani"></section>

    <!-- 2. BÖLÜM: GÖRSEL ANALİZ GRAFİKLERİ -->
    <section class="charts-grid">
        <div class="panel">
            <h2>Günlük Fiyat Değişimi (%)</h2>
            <div class="chart-box"><canvas id="degisimChart"></canvas></div>
        </div>
        <div class="panel">
            <h2>55 EMA ve Ichimoku Bulutuna Uzaklık (%)</h2>
            <div class="chart-box"><canvas id="uzaklikChart"></canvas></div>
            <div style="margin-top: 12px; padding: 10px 12px; background: rgba(255,255,255,0.04); border-left: 3px solid #f59e0b; border-radius: 6px; font-size: 0.78rem; color: #cbd5e1; line-height: 1.45;">
                <strong>Göstergeleri Nasıl Okumalıyız?</strong> 55 EMA ve Ichimoku bulutu piyasanın <em>denge merkezidir</em>. Fiyat bu ortalamalardan yukarı yönde aşırı uzaklaşırsa (<strong>+%8 ve üzeri</strong>) kâr realizasyonu ve düzeltme riski; aşağı yönde aşırı uzaklaşırsa (<strong>-%10 ve altı</strong>) sert tepki alımı (ortalamaya dönüş) potansiyeli artar.
            </div>
        </div>
    </section>

    <!-- 3. BÖLÜM: DETAYLI TEKNİK RAPOR TABLOSU -->
    <section class="panel">
        <h2>Varlık Bazlı Teknik Skor ve Sinyal Raporu</h2>
        <div class="table-wrapper">
            <table>
                <thead>
                    <tr>
                        <th>Enstrüman</th>
                        <th>Son Fiyat</th>
                        <th>Günlük (%)</th>
                        <th>55 EMA</th>
                        <th>Ichimoku Bulut</th>
                        <th>MACD (12,26,9)</th>
                        <th>Hacim (20G Ort.)</th>
                        <th>Ana Trend Durumu</th>
                    </tr>
                </thead>
                <tbody id="rapor-tablosu"></tbody>
            </table>
        </div>
    </section>
</div>

<script>
    let degisimChartObj = null;
    let uzaklikChartObj = null;
    let kalanSaniye = 60;

    async function verileriGetir() {
        try {
            const res = await fetch('/api/piyasa-verileri');
            const json = await res.json();
            document.getElementById('son-guncelleme').innerText = 'Güncelleme: ' + json.guncelleme;
            kalanSaniye = 60;
            arayuzuGuncelle(json.veriler);
        } catch (err) {
            document.getElementById('son-guncelleme').innerText = 'Sunucu uyanıyor, bekleyin...';
        }
    }

    function arayuzuGuncelle(veriler) {
        const kartlarDiv = document.getElementById('kartlar-alani');
        kartlarDiv.innerHTML = '';
        veriler.forEach(item => {
            const yonSinif = item.degisim >= 0 ? 'up' : 'down';
            const isaret = item.degisim >= 0 ? '+' : '';
            kartlarDiv.innerHTML += `
                <div class="card">
                    <div class="card-header">
                        <span class="card-title">${item.ad}</span>
                        <span class="card-pill ${yonSinif}">${isaret}%${item.degisim.toFixed(2)}</span>
                    </div>
                    <div class="card-price">${item.fiyat.toLocaleString('tr-TR', {minimumFractionDigits: 2, maximumFractionDigits: 4})}</div>
                    <div class="card-meta">
                        <span>55 EMA: <b>${item.ema55.toLocaleString('tr-TR', {maximumFractionDigits: 2})}</b></span>
                        <span>MACD: <b style="color:${item.macd_sinyal === 'AL' ? '#10b981' : '#ef4444'}">${item.macd_sinyal}</b></span>
                    </div>
                </div>
            `;
        });

        const tbody = document.getElementById('rapor-tablosu');
        tbody.innerHTML = '';
        veriler.forEach(item => {
            const degSinif = item.degisim >= 0 ? 'up' : 'down';
            const macdSinif = item.macd_sinyal === 'AL' ? 'up' : (item.macd_sinyal === 'SAT' ? 'down' : 'neutral');
            tbody.innerHTML += `
                <tr>
                    <td><strong>${item.ad}</strong></td>
                    <td><strong>${item.fiyat.toLocaleString('tr-TR', {minimumFractionDigits: 2, maximumFractionDigits: 4})}</strong></td>
                    <td><span class="status-badge ${degSinif}">${item.degisim >= 0 ? '+' : ''}%${item.degisim.toFixed(2)}</span></td>
                    <td>${item.ema55.toLocaleString('tr-TR', {minimumFractionDigits: 2, maximumFractionDigits: 4})}</td>
                    <td>${item.bulut_alt} - ${item.bulut_ust}</td>
                    <td><span class="status-badge ${macdSinif}">${item.macd_metin}</span></td>
                    <td>${item.hacim}</td>
                    <td>
                        <span class="status-badge ${item.trend_yon}">${item.trend} (${item.trend_detay})</span>
                        ${item.ema_uzaklik >= 8 ? '<div style="margin-top:4px; font-size:0.72rem; color:#f59e0b; font-weight:600;">⚠️ Ortalamadan Aşırı Uzak (Düzeltme Riski)</div>' : ''}
                        ${item.ema_uzaklik <= -10 ? '<div style="margin-top:4px; font-size:0.72rem; color:#38bdf8; font-weight:600;">⚡ Aşırı Satım Bölgesi (Tepki Potansiyeli)</div>' : ''}
                    </td>
                </tr>
            `;
        });

        const etiketler = veriler.map(v => v.kod);
        const degisimler = veriler.map(v => v.degisim);
        const emaUzakliklar = veriler.map(v => v.ema_uzaklik);
        const bulutUzakliklar = veriler.map(v => v.bulut_uzaklik);

        if (degisimChartObj) degisimChartObj.destroy();
        degisimChartObj = new Chart(document.getElementById('degisimChart'), {
            type: 'bar',
            data: {
                labels: etiketler,
                datasets: [{
                    label: 'Günlük Değişim (%)',
                    data: degisimler,
                    backgroundColor: degisimler.map(d => d >= 0 ? '#10b981' : '#ef4444'),
                    borderRadius: 6
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { display: false } },
                scales: {
                    x: { ticks: { color: '#cbd5e1' }, grid: { display: false } },
                    y: { ticks: { color: '#cbd5e1' }, grid: { color: 'rgba(255,255,255,0.08)' } }
                }
            }
        });

        if (uzaklikChartObj) uzaklikChartObj.destroy();
        uzaklikChartObj = new Chart(document.getElementById('uzaklikChart'), {
            type: 'bar',
            data: {
                labels: etiketler,
                datasets: [
                    {
                        label: '55 EMA Uzaklığı (%)',
                        data: emaUzakliklar,
                        backgroundColor: '#3b82f6',
                        borderRadius: 4
                    },
                    {
                        label: 'Ichimoku Bulut Uzaklığı (%)',
                        data: bulutUzakliklar,
                        backgroundColor: '#f59e0b',
                        borderRadius: 4
                    }
                ]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { labels: { color: '#e2e8f0' } } },
                scales: {
                    x: { ticks: { color: '#cbd5e1' }, grid: { display: false } },
                    y: { ticks: { color: '#cbd5e1' }, grid: { color: 'rgba(255,255,255,0.08)' } }
                }
            }
        });
    }

    setInterval(() => {
        kalanSaniye--;
        if (kalanSaniye <= 0) {
            verileriGetir();
        } else {
            document.getElementById('sayac').innerText = kalanSaniye;
        }
    }, 1000);

    verileriGetir();
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def ana_sayfa():
    return HTML_SAYFA


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
