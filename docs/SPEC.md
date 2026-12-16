# Project Specification: QuantCU Bootcamp 2026 — Crypto Statistical Arbitrage

> เอกสารฉบับนี้รวบรวมข้อตกลง สเปกโจทย์ และข้อกำหนดทางเทคนิคที่ล็อกไว้แล้วทั้งหมด เพื่อให้ทุกแชตและทุก Git Worktree ใช้เป็นแหล่งอ้างอิงตรงกันตลอดการทำงาน

---

## 1. ข้อมูลทั่วไปของโจทย์

- **รายการ:** QuantCU Bootcamp 2026 — Final Project (โครงงานวิจัยเชิงปริมาณ)
- **รูปแบบการทำงาน:** ทำเดี่ยว
- **กำหนดส่ง:** 31 มกราคม 2570
- **สิ่งที่ต้องส่ง:**
  1. รายงานวิจัยฉบับไฟล์ PDF ภาษาไทย (ใช้ภาษาอังกฤษสำหรับคำศัพท์เฉพาะทางได้) ความยาวไม่เกิน 20 หน้า (รวมรูปภาพและตาราง ไม่นับหน้าปก สารบัญ รายการอ้างอิง และภาคผนวก)
  2. ฟอนต์รายงาน: `TH SarabunPSK` หรือ `TH Sarabun New` ขนาด `14 pt` ระยะบรรทัด `1.0` หรือ `1.15`
  3. GitHub Repository ที่สามารถรันซ้ำได้ 100% ตั้งแต่การดาวน์โหลดข้อมูลจนได้ตัวเลขและกราฟทั้งหมดในรายงาน
- **ธีมที่เลือก:** **ธีม B — Relative Value (Statistical Arbitrage)**

---

## 1.5 คำถามวิจัยและ Economic Thesis (Phase 0 Locked)

- **คำถามวิจัย:** ภายใต้เงื่อนไขการวางหลักประกัน 50% ต่อฝั่งและรักษาระดับ Maintenance Margin รายวันไม่ต่ำกว่า 20% (เติมหลักประกันได้เฉพาะวันทำการแรกของเดือน) กลยุทธ์ Pairs Trading บน Binance USD-M Perpetual Futures ที่ใช้ Time-Varying Hedge Ratio (`Rolling OLS`, `1D Kalman Filter` หรือ `1D Kalman Filter + MPC`) ร่วมกับเงื่อนไขการเข้า-ออกแบบ `Asymmetric Rolling Empirical Quantiles` และกฎ `Stop-loss / Regime-Break` สามารถสร้าง Sharpe Ratio หลังหักค่าธรรมเนียมทั้งสองขาและ Funding Rate จริงในช่วง Out-of-Sample (`2024-01-01` ถึง `2026-11-30`) ได้สูงกว่า **Baseline** (`Static Hedge Ratio` จากช่วง Train + `Symmetric Z-score ±2.0 / 0.0`) หรือไม่?
- **Economic Thesis (3 ข้อบังคับ):**
  1. **ใครอยู่อีกฝั่งของการเทรด:** นักเก็งกำไรทิศทางที่ใช้ Leverage บน Perpetual Futures (Directional Retail / Momentum Chasers) ที่ไล่ราคาตามกระแสระยะสั้น รวมถึงผู้ถูกบังคับปิดสถานะ (Forced Liquidations) และ Market Makers ที่ต้องระบาย Inventory เมื่อเหรียญใดเหรียญหนึ่งในกลุ่มเดียวกันเกิดแรงกระชากชั่วคราว
  2. **ทำไมเขายอมเสียเงินส่วนนี้ให้เรา:** ฝ่ายไล่กระแสและฝ่ายที่ถูกบังคับปิดสถานะต้องการสภาพคล่องทันที (Immediacy) โดยไม่สนมูลค่าสัมพัทธ์ จึงยอมจ่าย *Liquidity/Immediacy Premium* ให้กับฝ่าย Market-Neutral ที่ถือสถานะสวนทางรอราคา Mean Reversion และในภาวะที่เหรียญฝั่งแพงมี Long Leverage สะสมจน Funding Rate เป็นบวกสูง ฝั่ง Short ของเราอาจได้รับส่วนต่าง Funding Rate ช่วยชดเชยความเสี่ยงระหว่างรอ Spread ปิด
  3. **เหตุการณ์แบบไหนทำให้ Thesis ใช้ไม่ได้:** (ก) **Structural Regime Break** เช่น การอนุมัติ Spot ETF เฉพาะเหรียญ, Protocol Hack/Depeg, หรือการเปลี่ยนแปลง Tokenomics ถาวรจน Spread ถ่างออกไม่กลับ, (ข) **Fat-Tail Liquidity Shock** (เช่น เม.ย. 2025) ที่ทำให้ Margin รายวันหลุด 20% ระหว่างเดือนจนถูกบังคับลด/ปิดสถานะก่อน Spread กลับมา, และ (ค) **Persistent Negative Funding Carry** เมื่อ Spread ปรับตัวช้ากว่า Half-life เดิมจนต้นทุน Funding กัดกินกำไรทั้งหมด

---

## 2. ตลาด สินทรัพย์ และกรอบกลยุทธ์

- **ตลาด:** Binance USD-M Perpetual Futures
- **กลยุทธ์:** Pairs Trading (Perp-to-Perp)
- **ความถี่และราคาที่ใช้:** ราคาปิดรายวัน ณ `00:00 UTC`
- **การ Annualize:** ใช้ $\sqrt{365}$ (เนื่องจากตลาดคริปโตเปิดซื้อขาย 365 วัน/ปี)
- **ต้นทุนการซื้อขาย:**
  - คิดค่าธรรมเนียม (Trading Fee / Slippage) ครบทั้ง 2 ขา (ฝั่ง Long และฝั่ง Short)
  - คิด **Funding Rate จริง** จากข้อมูลประวัติของ Binance USD-M Perpetual Futures
- **Universe เชิงจุดเวลา (Point-in-Time All-Sector Universe — ป้องกัน Look-ahead & Survivorship Bias):**
  - ครอบคลุมสัญญา USD-M Perpetual Futures ใน Binance **ทุกกลุ่มเศรษฐกิจ** (เช่น Layer-1, Payment/PoW, DeFi, Infrastructure/Oracle) ที่มี `onboardDate <= 2021-01-01` **รวมถึงสัญญาที่ถูก Delist หรือ Rebrand ในภายหลัง** (ห้ามคัดเฉพาะเหรียญที่ยัง Active ณ ปี 2026)
  - **จับคู่เฉพาะภายในกลุ่มเศรษฐกิจเดียวกัน (Sector-Matched Pairs Only)** เพื่อคงเหตุผลทางเศรษฐกิจและควบคุม Multiple Testing
  - **กฎจัดการ Delisting / Rebranding:** เหรียญที่ถูก Delist ระหว่างช่วง Train (2021–2023) ให้ปิดสถานะขาดทุนจริง ณ วันสุดท้ายที่มีราคาซื้อขายและหลุดการคัดเลือกก่อนสิ้นสุดช่วง Train (`2023-12-31`); เหรียญที่ผ่านช่วง Train แล้วถูก Delist/Rebrand กลางช่วง Test (2024–2026) **ห้ามย้อนลบคู่นั้นออก** ให้บังคับปิดสถานะ (Forced Settlement) ณ ราคาปิดวันสุดท้ายก่อนถูกถอดและรายงานผลตามจริง
- **รูปแบบ Regression และหน่วยของ Hedge Ratio ($\beta$) (Phase 0 Locked):**
  - ใช้ **Log-Price Regression**: $\ln P_{Y,t} = \alpha_t + \beta_t \ln P_{X,t} + \varepsilon_t$
  - **หน่วยของ $\beta_t$:** **USD ของเหรียญ $X$ ต่อ 1 USD ของเหรียญ $Y$** (ระบุกำกับในทุกตารางและกราฟ)
  - การคำนวณเงินวางและ P&L จริง: เมื่อเปิดสถานะด้วยงบวางเงิน $C_0$ กำหนดมูลค่าเริ่มต้น $N_Y = \frac{2 C_0}{1 + |\beta_t|}$ และ $N_X = |\beta_t| N_Y$ (เพื่อให้เงินวางตั้งต้น $0.5(N_Y + N_X) = C_0$ พอดี) จากนั้นแปลงเป็นจำนวนเหรียญจริง $q_Y = N_Y / P_{Y,0}$, $q_X = N_X / P_{X,0}$ เพื่อคำนวณ Mark-to-Market P&L, Funding Rate และ Maintenance Margin 20% รายวันจากราคาปิดจริง $P_{Y,t}, P_{X,t}$

---

## 3. การแบ่งช่วงข้อมูล (ห้ามแก้ไขหลังรัน Test)

| ช่วงข้อมูล | วันเริ่มต้น | วันสิ้นสุด | วัตถุประสงค์ |
| :--- | :---: | :---: | :--- |
| **Train (In-Sample)** | `2021-01-01` | `2023-12-31` | สกรีนคู่เหรียญ ทดสอบ Cointegration ประมาณค่าพารามิเตอร์ เปรียบเทียบ Configuration และตั้ง Risk Limit / Kill Rule (3 ปี — ผ่านเกณฑ์ขั้นต่ำ 3 ปี) |
| **Test (Out-of-Sample)** | `2024-01-01` | `2026-11-30` | เก็บไว้ตรวจคำตอบ รันได้เพียงครั้งเดียวหลังล็อก Configuration จากช่วง Train แล้ว (~2 ปี 11 เดือน — ผ่านเกณฑ์ขั้นต่ำ 2 ปี) |
| **Crisis Period** | `2025-04-01` | `2025-04-30` | รายงานผลแยกในช่วงวิกฤต (เม.ย. 2025: สหรัฐฯ ประกาศภาษีนำเข้า) |

---

## 4. กฎ Margin และ Position Sizing (เงื่อนไขกองทุน ธีม B)

1. **เงินวางตั้งต้น (Initial Capital / Collateral):**
   - ต้องวางเงินเท่ากับ **50% ของมูลค่าฝั่งซื้อ + 50% ของมูลค่าฝั่งขาย** ต่อหนึ่งสถานะ (เช่น Long 1 ล้านบาท และ Short 1 ล้านบาท ต้องวางเงิน 1 ล้านบาท)
   - การคำนวณผลตอบแทน (Return), Sharpe Ratio และ Drawdown ใช้กำไรขาดทุน **หารด้วยเงินที่วาง**
2. **Maintenance Margin รายวัน:**
   - เงิน Margin = เงินที่วาง + กำไรขาดทุนสะสมของสถานะที่ยังเปิดอยู่ (Unrealized P&L รวม Funding Rate)
   - ณ ราคาปิดทุกวัน เงิน Margin ต้อง **ไม่ต่ำกว่า 20% ของมูลค่าสถานะรวมสองฝั่ง**
3. **กฎการเติมหลักประกันและการบังคับลดสถานะ:**
   - สามารถเติมเงินหลักประกันได้ **เดือนละครั้ง เฉพาะวันทำการแรกของเดือน**
   - หาก Margin หลุดต่ำกว่า 20% ระหว่างเดือน (ก่อนถึงวันเติมหลักประกัน) ต้อง **ลดหรือปิดสถานะในวันทำการถัดไป** จนระดับ Margin กลับมาไม่ต่ำกว่า 20%
   - ต้องบันทึกและรายงานระดับ Margin ต่ำสุดที่เกิดขึ้น รวมถึงจำนวนครั้งที่ต้องลด/ปิดสถานะเพราะ Margin

---

## 5. Method ที่ต้องเขียนเองจากสูตร (2 ตัวหลัก)

ต้องพัฒนาโค้ดคำนวณจากสูตรคณิตศาสตร์โดยตรง (ไม่เรียกใช้ฟังก์ชันสำเร็จรูป) และเขียน Unit Test เปรียบเทียบ **ผลต่างสูงสุด (Max Absolute Error)** กับ Library มาตรฐาน เพื่อรายงานในภาคผนวก:

1. **OLS Regression + Half-Life Estimation (AR(1)):**
   - คำนวณค่าสัมประสิทธิ์ $\alpha, \beta$ (Hedge Ratio) จากสูตร OLS และประมาณค่า Half-Life ของ Spread จากแบบจำลอง AR(1) ($\Delta s_t = \phi s_{t-1} + c + \varepsilon_t$)
   - เทียบผลกับ `statsmodels` / `numpy` / `scipy`
2. **1D Kalman Filter:**
   - เขียน State-Space Update Equations (Predict / Update Step) สำหรับประมาณค่า Time-Varying Hedge Ratio $\beta_t$ (และ Intercept $\alpha_t$ ตามแบบจำลองที่กำหนด)
   - เทียบผลกับ Library หรือ Reference Implementation ที่ตรวจสอบได้

---

## 6. การออกแบบการทดลอง: 12 Configurations (3×2×2) เทียบ Baseline (Phase 0 Locked)

### Baseline (ตามเกณฑ์ธีม B)
- **Static Hedge Ratio** ($\beta_{\text{train}}$) ที่ประมาณค่าคงที่จาก Log-Price ช่วง Train
- กฎการเทรด **Symmetric Z-score**: เข้าสถานะที่ $\pm 2.0$, ปิดสถานะ (ออก) ที่ $0.0$

### 12 Configurations (3 มิติ: 3 × 2 × 2)
- **มิติที่ 1 — วิธีประมาณ Hedge Ratio & Execution Control (3 ค่า):**
  1. `Rolling OLS` (เขียนเองจากสูตร OLS + AR(1) Half-Life)
  2. `1D Kalman Filter` (เขียนเองจากสูตร State-Space Predict/Update)
  3. `1D Kalman Filter + MPC` (Receding-Horizon Convex Control ตาม Boyd et al. 2017: ลด Tracking Error ปรับความเสี่ยง + L1 Trading Cost 2 ขา + Expected Funding Carry ภายใต้ Position Limits และกันชน Maintenance Margin $\ge 25\%$ เพื่อลดโอกาสหลุด 20% ระหว่างเดือน; ฟิกซ์พารามิเตอร์จากทฤษฎีและค่าธรรมเนียมจริง ห้าม Grid Search เกินความจำเป็น)
- **มิติที่ 2 — เกณฑ์เข้า-ออก Spread (2 ค่า):**
  1. `Symmetric Z-score`: เข้าที่ $\pm 2.0\sigma$, ออกที่ $0.0$
  2. `Asymmetric Rolling Empirical Quantiles` (Non-parametric): เข้า Long เมื่อ Spread $< Q_{2.5\%}$, เข้า Short เมื่อ Spread $> Q_{97.5\%}$, ออกที่ Median $Q_{50\%}$ เพื่อรองรับความเบ้ (Skewness) และ Fat Tails โดยคง Tail Probability เทียบเท่า $\pm 1.96\sigma$
- **มิติที่ 3 — การบริหารความเสี่ยงระดับสถานะ (2 ค่า):**
  1. `ไม่มี Stop-loss`
  2. `มี Stop-loss / Regime-Break Rule`

| Config | Model / Execution Method | Threshold Rule | Stop-loss / Regime-Break |
| :---: | :--- | :--- | :--- |
| **C1** | Rolling OLS | Symmetric Z-score ($\pm 2.0 / 0.0$) | ไม่มี |
| **C2** | Rolling OLS | Symmetric Z-score ($\pm 2.0 / 0.0$) | มี |
| **C3** | Rolling OLS | Asymmetric Quantile ($Q_{2.5\%}/Q_{97.5\%} \to Q_{50\%}$) | ไม่มี |
| **C4** | Rolling OLS | Asymmetric Quantile ($Q_{2.5\%}/Q_{97.5\%} \to Q_{50\%}$) | มี |
| **C5** | 1D Kalman Filter | Symmetric Z-score ($\pm 2.0 / 0.0$) | ไม่มี |
| **C6** | 1D Kalman Filter | Symmetric Z-score ($\pm 2.0 / 0.0$) | มี |
| **C7** | 1D Kalman Filter | Asymmetric Quantile ($Q_{2.5\%}/Q_{97.5\%} \to Q_{50\%}$) | ไม่มี |
| **C8** | 1D Kalman Filter | Asymmetric Quantile ($Q_{2.5\%}/Q_{97.5\%} \to Q_{50\%}$) | มี |
| **C9** | 1D Kalman Filter + MPC | Symmetric Z-score ($\pm 2.0 / 0.0$) | ไม่มี |
| **C10** | 1D Kalman Filter + MPC | Symmetric Z-score ($\pm 2.0 / 0.0$) | มี |
| **C11** | 1D Kalman Filter + MPC | Asymmetric Quantile ($Q_{2.5\%}/Q_{97.5\%} \to Q_{50\%}$) | ไม่มี |
| **C12** | 1D Kalman Filter + MPC | Asymmetric Quantile ($Q_{2.5\%}/Q_{97.5\%} \to Q_{50\%}$) | มี |

- **เกณฑ์การเลือก:** วัดผลทุกแบบ (Baseline + C1–C12) หลังหักต้นทุนและ Funding Rate ในช่วง Train แล้วเลือก **เพียง 1 Configuration** พร้อมกำหนด Position Size, Risk Limit และ Kill Rule ก่อนปลดล็อกไปรันช่วง Test ครั้งเดียว (บันทึกผลครบทุกแบบใน Ledger และภาคผนวก เพื่อคำนวณ Deflated Sharpe Ratio ด้วย $N$ ที่แท้จริง)

---

## 7. รายการตรวจสอบบังคับตามสเปกโจทย์

### งานเพิ่มเฉพาะธีม B
- ระบุ **หน่วยของ Hedge Ratio** กำกับทุกครั้ง (เช่น จำนวนเหรียญต่อเหรียญ หรือ USD ต่อ USD) และระบุชัดเจนว่าได้จาก Regression ของ **ระดับราคา (Price Level / Log-Price)** หรือ **ผลตอบแทน (Return)**
- มีอย่างน้อย 1 Configuration ที่ใช้ Time-Varying Hedge Ratio (Rolling OLS / Kalman Filter) เทียบกับค่าคงที่จากช่วง Train
- ทดสอบ **Cointegration ซ้ำในช่วง Test** และเปรียบเทียบ **Half-Life ช่วง Train** กับ **ระยะเวลาถือครองจริงเฉลี่ยในช่วง Test**
- กราฟและตารางบังคับในรายงาน: กราฟ Spread พร้อมจุดเข้า-ออก, กราฟ Margin รายวันเทียบเส้น 20%, ผลทดสอบความสัมพันธ์ช่วง Train & Test และตาราง P&L ต่อรอบเทรด

### การตรวจสอบความน่าเชื่อถือและความเสี่ยง (Credible Backtesting & Risk)
- **Look-ahead Bias Test:** จงใจเลื่อนข้อมูลที่ใช้ตัดสินใจไปข้างหน้า 1 งวด แล้วรายงานการเปลี่ยนแปลงของ Sharpe Ratio พร้อมคำอธิบาย
- **Deflated Sharpe Ratio (DSR):** คำนวณให้ Configuration ที่เลือก โดยนับจำนวน Configuration ทั้งหมดที่เคยทดลอง
- **Cost Sensitivity & Breakeven Cost:** รันซ้ำที่ต้นทุน 2 เท่า และหาต้นทุนจุดคุ้มทุนที่ทำให้ Sharpe Ratio เท่ากับ Baseline ที่ดีที่สุด
- **Risk Limit & Kill Rule:** วัด Max Drawdown, VaR 95% และ Expected Shortfall 95% จากช่วง Train เพื่อตั้ง Limit และ Kill Rule **ก่อนรันช่วง Test** จากนั้นรายงานจำนวนครั้งที่ทะลุ Limit, วันที่ Kill Rule ทำงาน, ผลช่วงวิกฤต (เม.ย. 2025) และเทียบผลแบบเดินต่อจนจบกับแบบหยุดตามกฎ

---

## 8. Guardrail หลัก (กฎเหล็กห้ามละเมิด)

> **ห้ามแตะ ดู หรือใช้ข้อมูลช่วง Test (`2024-01-01` ถึง `2026-11-30`) ระหว่างการสกรีนคู่เหรียญ การเลือกคู่เหรียญ การจูนพารามิเตอร์ การตั้ง Limit/Kill Rule และการเลือก Configuration เด็ดขาด**

- การตัดสินใจ ณ วัน $t$ ต้องใช้เฉพาะข้อมูลที่เผยแพร่แล้วก่อนวัน $t$ (Strictly Causal / Walk-Forward)
- ห้ามย้ายวันแบ่งข้อมูล Train/Test หลังจากเริ่มรันช่วง Test แล้ว
- ต้องรายงานผลช่วง Test ตามความจริง แม้ผลลัพธ์จะแพ้ Baseline
