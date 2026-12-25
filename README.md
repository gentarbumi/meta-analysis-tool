# Meta-Analysis Tool

Web app buat meta-analysis systematic review — upload CSV, langsung keluar forest plot, funnel plot, I², Egger's test, dan subgroup analysis.

## Fitur
- Upload CSV data studi (drag & drop / file picker)
- Random effects model (DerSimonian-Laird)
- Forest plot + funnel plot (PNG, bisa di-download)
- I² heterogeneity, Q test, Egger's test publication bias
- Subgroup analysis otomatis per kolom `group`
- Template CSV + panduan format

## Cara jalanin lokal
```bash
pip install -r requirements.txt
python app.py
# Buka http://localhost:5000
```

## Deploy ke Render (gratis)
1. Push repo ini ke GitHub
2. Di render.com → New Web Service → connect repo ini
3. Build command : `pip install -r requirements.txt`
4. Start command : `gunicorn app:app`
5. Deploy → dapat URL publik

## Format CSV
Kolom wajib :
- `study_id` — ID unik studi
- `effect_size_type` — SMD / RR / OR / MD
- `effect_value` — nilai effect size
- `se_or_ci_upper` (SE) ATAU `se_or_ci_lower` + `se_or_ci_upper` (CI bounds, auto-konversi ke SE)

Kolom opsional :
- `author`, `year`, `outcome` — identitas
- `group` — label subgroup (misal "water", "ethanol")

Download template : `static/data_template.csv`

## Stack
Flask + pandas + numpy + matplotlib + scipy