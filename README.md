# QuantCU Bootcamp 2026 — Crypto Statistical Arbitrage (Theme B: Relative Value)

โปรเจกต์วิจัยเชิงปริมาณ (Final Project) สำหรับ **QuantCU Bootcamp 2026** ภายใต้ **ธีม B: Relative Value (Statistical Arbitrage)** โดยศึกษาและทดสอบกลยุทธ์ **Pairs Trading (Perp-to-Perp)** บนตลาด **Binance USD-M Perpetual Futures**

---

## 1. ภาพรวมโปรเจกต์

- **ธีมและกลยุทธ์:** ธีม B — Relative Value (Statistical Arbitrage) ด้วยกลยุทธ์ Pairs Trading แบบ Perp-to-Perp โดยใช้ข้อมูลราคาปิดรายวัน ณ `00:00 UTC`, Annualize ด้วย $\sqrt{365}$, และหักต้นทุนการเทรดครบทั้ง 2 ขา พร้อม **Funding Rate จริง** และกฎ Margin ของกองทุน (วางเงินตั้งต้น 50% ต่อฝั่ง, Maintenance Margin รายวัน $\ge 20\%$, เติมหลักประกันได้เฉพาะวันทำการแรกของเดือน)
- **ช่วงเวลาข้อมูล (ล็อกไว้ล่วงหน้าก่อนการทดลอง):**
  - **Train (In-Sample):** `2021-01-01` ถึง `2023-12-31` (3 ปี)
  - **Test (Out-of-Sample):** `2024-01-01` ถึง `2026-11-30` (ห้ามแตะระหว่างการสกรีนและเลือกโมเดล)
  - **Crisis Period:** เมษายน 2025 (สหรัฐฯ ประกาศภาษีนำเข้า)
- **แกนการทดลอง:** เปรียบเทียบ **4 Configurations** (Rolling OLS vs. 1D Kalman Filter × ไม่มี Stop-loss vs. มี Stop-loss / Regime-Break Rule) กับ **Baseline** (Static Hedge Ratio จาก Train + Z-score เข้า $\pm 2$ ออก $0$) โดยเขียน Method หลักเองจากสูตร 2 ตัว ได้แก่ **OLS Regression + Half-Life (AR(1))** และ **1D Kalman Filter**
- **สถานะปัจจุบัน:** อยู่ในระหว่าง **Phase 1 — Pair Screening** (เตรียมโครงสร้างโปรเจกต์ สเปก และข้อมูลช่วง Train)

รายละเอียดข้อตกลงและข้อกำหนดทั้งหมดสามารถดูได้ที่ [docs/SPEC.md](docs/SPEC.md)

---

## 2. แผนผังโครงสร้างโฟลเดอร์ (Project Structure)

```text
quantcu-2026-crypto-stat-arb/
├── docs/                  # เอกสารสเปกโจทย์ (PDF) และข้อตกลงกลางของโปรเจกต์ (SPEC.md)
├── data/
│   ├── raw/               # ข้อมูลดิบจาก Binance API (ราคาปิดรายวัน + Funding Rate) [ไม่เก็บใน Git]
│   └── processed/         # ข้อมูลที่คลีนและแบ่ง Train/Test เรียบร้อยแล้ว [ไม่เก็บใน Git]
├── src/                   # โค้ดหลักทั้งหมดของโปรเจกต์
│   ├── __init__.py
│   ├── data_loader.py     # (Planned) ดาวน์โหลด คลีน และจัดเก็บข้อมูลราคา + Funding Rate จาก Binance
│   ├── screening.py       # (Planned) สกรีนคู่เหรียญและทดสอบ Cointegration / Half-Life บนช่วง Train
│   ├── models.py          # (Planned) Method ที่เขียนเองจากสูตร (OLS + AR(1) Half-Life, 1D Kalman Filter)
│   ├── backtest.py        # (Planned) Engine จำลองการเทรด คิดค่าธรรมเนียม Funding Rate และกฎ Margin 20%
│   └── validation.py      # (Planned) Look-ahead Test, Deflated Sharpe Ratio, Cost Stress Test และ Risk/Kill Rule
├── tests/                 # Unit Test เปรียบเทียบ Method ที่เขียนเองกับ Library มาตรฐาน (numpy/scipy/statsmodels)
├── results/
│   ├── figures/           # กราฟผลลัพธ์สำหรับใส่ในรายงาน
│   └── tables/            # ตารางผลลัพธ์ (CSV/Markdown) สำหรับรายงานและภาคผนวก
├── report/                # ไฟล์ร่างรายงานฉบับสมบูรณ์ (PDF ไม่เกิน 20 หน้า ฟอนต์ TH Sarabun 14 pt)
├── main.py                # (Planned) Entry point สำหรับรัน pipeline ทั้งหมดซ้ำได้ตั้งแต่โหลดข้อมูลจนได้ผลลัพธ์
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 3. วิธีติดตั้งและรันซ้ำ (Setup & Reproduction)

### 3.1 สร้าง Virtual Environment และติดตั้งแพ็กเกจ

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

### 3.2 รันซ้ำทั้ง Pipeline

> ⏳ *อยู่ระหว่างพัฒนา — จะอัปเดตคำสั่งและพารามิเตอร์สำหรับรัน `python main.py` (ตั้งแต่ดาวน์โหลดข้อมูล สกรีนคู่เหรียญ รัน Backtest จนถึงสร้างกราฟและตารางผลลัพธ์ทั้งหมด) เมื่อเขียนโค้ดเสร็จสมบูรณ์*

```bash
# ตัวอย่างคำสั่งที่จะใช้เมื่อโค้ดพร้อมใช้งาน
# python main.py
# pytest tests/
```
