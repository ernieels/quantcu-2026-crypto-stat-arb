# QuantCU Bootcamp 2026 — Crypto Statistical Arbitrage (Theme B: Relative Value)

โปรเจกต์วิจัยเชิงปริมาณ (Final Project) สำหรับ **QuantCU Bootcamp 2026** ภายใต้ **ธีม B: Relative Value (Statistical Arbitrage — Edward O. Thorp)** ศึกษาและทดสอบกลยุทธ์ **Pairs Trading (Perp-to-Perp)** บนตลาด **Binance USD-M Perpetual Futures** ภายใต้กรอบ Zero Survivorship Bias, Real Historical Funding Rate, ค่าธรรมเนียมครบ 2 ขา และกฎ Maintenance Margin ของกองทุนอย่างเคร่งครัด

---

## 1. ภาพรวมโปรเจกต์และสเปกที่ล็อกไว้ (Locked Specification)

- **ธีมและตลาด:** ธีม B — Relative Value (Statistical Arbitrage) บน **Binance USD-M Perpetual Futures** ใช้ข้อมูลราคาปิดรายวัน ณ `00:00 UTC`, Annualize ด้วย $\sqrt{365}$ (ตลาดคริปโตเปิด 24/7)
- **Point-in-Time Universe (Zero Survivorship Bias):** เหรียญเดี่ยว `79` สัญญาที่มี `onboardDate <= 2021-01-01` แบ่งเป็น `7` Sector (`511` คู่เหรียญภายใน Sector เดียวกัน; ตัดดัชนี `DEFIUSDT` ออก), ทำ Zero-Volume Zombie Candle Masking (`1,141` แท่ง), และ Force-Settle เหรียญที่ Delist/Rebrand ในวันซื้อขายสุดท้าย (`6` เหรียญช่วง Train เช่น `CVCUSDT` ถูกปิดบังคับวันที่ `2022-11-30`)
- **Log-Price Regression & หน่วย Hedge Ratio ($\beta$):**
  $$\ln P_{Y,t} = \alpha_t + \beta_t \ln P_{X,t} + \varepsilon_t$$
  ระบุหน่วยของ Hedge Ratio ($\beta$) เป็น **`USD of X per 1 USD of Y`** (มูลค่า Notional ของเหรียญ X ต่อ 1 USD ของเหรียญ Y) แล้วแปลงเป็นจำนวนเหรียญจริง (`q_Y`, `q_X`) ณ วันเปิด/ปรับสถานะเพื่อคำนวณ Daily MTM P&L, Funding Cash Flow และ Margin Ratio รายวัน
- **2 Method ที่เขียนเองจากสูตรคณิตศาสตร์ (`src/models.py`):**
  1. **OLS Regression + AR(1) Half-Life + Rolling OLS (`w=60`)** — เทียบกับ `statsmodels.api.OLS`, `np.linalg.lstsq`, และ `statsmodels.RollingOLS` (Max Abs Error $\le 1.35 \times 10^{-13}$)
  2. **2-State 1D Kalman Filter (Joseph Covariance Update)** — เทียบกับ `statsmodels.tsa.statespace.MLEModel` (Max Abs Error $\le 1.18 \times 10^{-11}$, ผ่าน `57/57` parity checks)
- **กฎต้นทุนและ Margin ธีม B:**
  - ต้นทุนซื้อขาย `8 bps/leg/side` (`5 bps` Taker Fee + `3 bps` Slippage) หักครบทั้ง 2 ขา (Long & Short) พร้อม **Real Historical Binance Funding Rate** (รวมแบบ Half-Open `[D, D+1)` ไม่ double-count)
  - วางเงินตั้งต้น `50%` ของมูลค่าฝั่งซื้อ + `50%` ของมูลค่าฝั่งขาย (เก็บ Reserve Cash `35%` ของแต่ละ Sleeve), Maintenance Margin รายวัน ณ ราคาปิด $\ge 20\%$, เติมเงินได้เฉพาะ **วันทำการแรกของเดือน** และหากหลุด `< 20%` ระหว่างเดือนต้องลดสถานะในวันถัดไปจนกลับมา $\ge 25\%$
- **ช่วงเวลาข้อมูลและชุดการทดลอง (`21 Train + 1 One-Shot OOS = 22 Trials`):**
  - **Train (In-Sample):** `2021-01-01` ถึง `2023-12-31` (`914` วันเทรดจริงตั้งแต่ `2021-07-01`) — ทดสอบ `Baseline` (`Static OLS + Sym Z`) + 12 Configurations (`C1–C12`: `3 Model [Rolling OLS / Kalman d=1e-4 / Kalman+MPC]` $\times$ `2 Threshold [Sym Z / Asym Quantiles]` $\times$ `2 Risk [No Stop / Leung-Li Stop]`) + 8 Timescale-Matched Kalman `d=1e-6` (`C5b–C12b`)
  - **Test (One-Shot Out-of-Sample):** `2024-01-01` ถึง `2026-11-30` (`1,065` วัน) รวมช่วงวิกฤต **April 2025 US Tariff Shock (`2025-04-01..2025-04-30`)** — ปลดล็อกและรันเพียง **ครั้งเดียว** หลังลงทะเบียน Risk Limits & Kill Rule ล่วงหน้า

---

## 2. สรุปผลลัพธ์หลัก (Train vs One-Shot Out-of-Sample Test)

> **Regression Space:** `log_price` | **Hedge Ratio ($\beta$) Unit:** `USD of X per 1 USD of Y` | **Annualization:** $\sqrt{365}$ | **Costs:** `8 bps/leg/side` + Real Funding

| Split / Strategy | Sharpe | Ann. Return | Total Return | Max DD | Net PnL (USD) | Trades | Min Margin % | Breaches (<20%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Train** (`2021-07..2023-12`) \| `C3_rolling_ols_asym_q_nostop` | **0.694** | +14.98% | +41.85% | 22.18% | +41,850.51 | 158 | -10.32% | 4 |
| **Train** (`2021-07..2023-12`) \| `Baseline_static_ols_sym_z` | 0.586 | +14.38% | +40.00% | 33.53% | +39,996.34 | 68 | 2.02% | 12 |
| **OOS** (`2024-01..2026-11`) \| `C3` (Unstopped, Trial `#22`) | **-0.535** | -13.96% | -35.52% | 42.19% | -35,516.91 | 170 | 10.63% | 16 |
| **OOS** (`2024-01..2026-11`) \| `C3` (Kill-Stopped `2025-06-28`) | -0.654 | -12.05% | **-31.25%** | **34.02%** | **-31,253.93** | 90 | — | — |
| **OOS** (`2024-01..2026-11`) \| `Baseline_static_ols_sym_z` | -1.051 | -28.57% | -62.53% | 67.36% | -62,531.84 | 70 | 4.94% | 16 |

- **สรุปเชิงประจักษ์:** `C3` ชนะ `Baseline` ในทุกเงื่อนไขทั้งช่วง Train (`+0.108` Sharpe) และ One-Shot OOS (`+0.516` Sharpe, รักษาเงินทุนได้มากกว่า `+$27,015`, ชนะทุกระดับค่าธรรมเนียม `0–25 bps` และความเครียด Funding `0x/1x/2x`) และ **Kill Rule ที่ตั้งล่วงหน้า (`DD > 33.27%`) ทำงานวันที่ `2025-06-28` ช่วยรักษาเงินสดเพิ่ม `+$4,262.98`** อย่างไรก็ตาม ผล OOS สุทธิติดลบยืนยันคำเตือนล่วงหน้าของ Deflated Sharpe Ratio (`DSR(N=21) = 0.3971 < 0.95`) โดยมีสาเหตุหลักจากการเสื่อมของ Static Cointegration (`EG 5.4%` เทียบกับ `Gregory-Hansen Regime-Shift 21.4%`) และ Half-Life ที่ขยายตัวกว่า 2 เท่า (`4.72d -> 10.13d`) จึง **ไม่แนะนำให้นำไปเทรดจริงแบบ Standalone รายวัน (`1D`)**

---

## 3. โครงสร้าง Repository (Project Structure)

```text
quantcu-2026-crypto-stat-arb/
├── docs/
│   ├── SPEC.md                                        # สเปกกลางและข้อตกลงของโปรเจกต์
│   └── QuantBootCamp_FinalProject_Goal.pdf            # โจทย์และเกณฑ์คะแนน QuantCU 2026
├── data/
│   ├── raw/                                           # ข้อมูลดิบจาก Binance [ไม่อยู่ใน Git]
│   └── processed/                                     # Parquet ช่วง Train/Test [ไม่อยู่ใน Git]
├── src/
│   ├── __init__.py
│   ├── data_loader.py                                 # ดาวน์โหลด คลีน zombie candles และแบ่ง Train/Test
│   ├── models.py                                      # Method เขียนเองจากสูตร (OLS, AR(1) HL, Rolling OLS, 1D Kalman)
│   ├── pair_selector.py                               # คัดกรอง F1–F5, Engle-Granger, Gregory-Hansen, Leung-Li Health
│   ├── screening.py                                   # Compatibility facade ของ pair_selector
│   ├── mpc_controller.py                              # Convex Receding-Horizon MPC (Boyd et al., 2017)
│   ├── backtest.py                                    # Portfolio Backtest Engine ภายใต้กฎ Margin 50%/20% ธีม B
│   ├── run_train_experiments.py                       # รัน Train 21 Configurations (Baseline + C1–C12 + C5b–C12b)
│   ├── validation.py                                  # DSR, Look-ahead Contrast, Cost/Funding Stress, Regimes, Placebo
│   ├── run_oos_test.py                                # One-Shot OOS Test (2024–2026), Kill Rule, Apr 2025 Crisis, Cointegration Audit
│   ├── parity_check.py                                # เทียบความแม่นยำ Method ที่เขียนเองกับ statsmodels/numpy
│   └── figures.py                                     # สร้างกราฟมาตรฐานงานตีพิมพ์ 6 รูป (300 DPI) + figures_manifest.json
├── tests/                                             # Unit tests ครบทุกโมดูล (pytest tests/)
├── results/
│   ├── figures/                                       # รูปที่ 1–6 (300 DPI PNG) และ figures_manifest.json
│   └── tables/                                        # ตารางผลลัพธ์ CSV/Markdown/JSON/Parquet และภาคผนวก 22 Trials
├── report/
│   ├── build_report.py                                # สร้างรายงานวิจัยภาษาไทย PDF (TH Sarabun New 14 pt) จากตารางจริง
│   ├── fonts/                                         # ฟอนต์ TH Sarabun New Open-Source TTF
│   └── QuantCU2026_ThemeB_Crypto_StatArb_Report.pdf   # รายงานฉบับสมบูรณ์ (<= 20 หน้าเนื้อหา)
├── main.py                                            # Reproducible CLI entry point รันซ้ำได้ครบทั้ง Pipeline
├── requirements.txt
└── README.md
```

---

## 4. วิธีติดตั้งและรันซ้ำ (Setup & Reproduction)

### 4.1 สร้าง Virtual Environment และติดตั้งแพ็กเกจ

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 4.2 รัน Unit Tests และ Pipeline ทั้งหมดซ้ำ

```powershell
# 1) รัน Unit Tests ทั้งหมด (รวม Parity Test เทียบ Method เขียนเองกับ statsmodels/numpy)
pytest tests/

# 2) รัน Pipeline เต็มตั้งแต่โหลดข้อมูล -> Parity -> Screening -> Train 21 Trials -> Validation -> OOS -> 6 Figures
python main.py

# ตัวเลือกเสริมของ main.py
python main.py --skip-download                   # ใช้ข้อมูลแคชใน data/processed/
python main.py --train-only                      # รันเฉพาะช่วง Train (ข้าม OOS)
python main.py --figures-only                    # สร้างเฉพาะรูปที่ 1–6 ใหม่จาก results/tables/
python main.py --skip-download --skip-validation # รันซ้ำแบบเร็ว (ข้าม 50-perm Placebo)

# 3) สร้างรายงานวิจัยภาษาไทยฉบับสมบูรณ์ (PDF, TH Sarabun New 14 pt; ต้องมี Google Chrome)
python report/build_report.py
```
