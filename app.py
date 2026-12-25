from flask import Flask, render_template, request, send_from_directory, send_file
import pandas as pd
import numpy as np
import math
import os
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['OUTPUT_FOLDER'] = 'output'

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['OUTPUT_FOLDER'], exist_ok=True)
os.makedirs('static', exist_ok=True)

def load_data(filepath):
    df = pd.read_csv(filepath)
    required = ['study_id', 'effect_size_type', 'effect_value']
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Kolom wajib hilang: {missing}")
    
    # Detect SE vs CI bounds
    if 'se_or_ci_lower' in df.columns and 'se_or_ci_upper' in df.columns:
        lo = df['se_or_ci_lower']
        hi = df['se_or_ci_upper']
        df['se'] = (hi - lo) / 3.92
        df['ci_lower'] = lo
        df['ci_upper'] = hi
    elif 'se_or_ci_upper' in df.columns:
        df['se'] = df['se_or_ci_upper']
        df['ci_lower'] = df['effect_value'] - 1.96*df['se']
        df['ci_upper'] = df['effect_value'] + 1.96*df['se']
    else:
        raise ValueError("Butuh kolom se_or_ci_upper (SE) atau se_or_ci_lower+se_or_ci_upper (CI bounds)")
    
    df = df.dropna(subset=['effect_value', 'se'])
    df = df[df['se'] > 0]
    if len(df) == 0:
        raise ValueError("Tidak ada data valid setelah pembersihan")
    return df

def random_effects(es, se):
    w = 1/se**2
    Q = (w*(es - (w*es).sum()/w.sum())**2).sum()
    k = len(es)
    C = w.sum() - (w**2).sum()/w.sum()
    tau2 = max(0, (Q-(k-1))/C)
    wr = 1/(se**2 + tau2)
    pooled = (wr*es).sum()/wr.sum()
    se_pooled = math.sqrt(1/wr.sum())
    I2 = max(0, (Q-(k-1))/Q)*100 if Q > 0 else 0
    return pooled, se_pooled, tau2, Q, I2

def forest_plot(df, pooled, se_pooled, title, outfile):
    fig, ax = plt.subplots(figsize=(10, max(4, len(df)*0.5)))
    ylabels = []
    n = len(df)
    for i, (_, row) in enumerate(df.iterrows()):
        y = n - i
        ylabels.append(row['study_id'])
        ax.plot([row['ci_lower'], row['ci_upper']], [y, y], 'k-', lw=1.5)
        ax.plot(row['effect_value'], y, 'ks', markersize=6)
        ax.plot([row['ci_lower'], row['ci_lower']], [y-0.1, y+0.1], 'k-', lw=1)
        ax.plot([row['ci_upper'], row['ci_upper']], [y-0.1, y+0.1], 'k-', lw=1)
    y_pooled = 0
    ax.plot([pooled-1.96*se_pooled, pooled+1.96*se_pooled], [y_pooled, y_pooled], 'k-', lw=2)
    ax.plot(pooled, y_pooled, 'kd', markersize=8)
    ax.axvline(x=0, color='gray', ls='--', lw=0.8)
    ax.set_yticks(list(range(1, n+1))+[0])
    ax.set_yticklabels(ylabels+['Pooled'])
    ax.invert_yaxis()
    ax.set_xlabel('Effect size')
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(outfile, dpi=150)
    plt.close()

def funnel_plot(df, outfile):
    fig, ax = plt.subplots(figsize=(8,6))
    ax.scatter(df['effect_value'], 1/df['se']**0.5, alpha=0.7)
    ax.axvline(x=df['effect_value'].mean(), color='red', ls='--', label='Mean effect')
    ax.set_xlabel('Effect size')
    ax.set_ylabel('Precision (1/SE)')
    ax.set_title('Funnel plot (visual assessment of publication bias)')
    ax.legend()
    plt.tight_layout()
    plt.savefig(outfile, dpi=150)
    plt.close()

def egger_test(df):
    intercept, slope, r, p_value, std_err = stats.linregress(1/df['se'], df['effect_value'])
    return {'intercept': intercept, 'slope': slope, 'p_value': p_value}

def subgroup_analysis(df, group_col):
    results = []
    for grp, sub in df.groupby(group_col):
        if len(sub) < 2:
            continue
        pooled, se, tau2, Q, I2 = random_effects(sub['effect_value'], sub['se'])
        results.append({
            'group': grp, 'k': len(sub), 'pooled': f"{pooled:.4f}",
            'se': se, 'ci': f"{pooled-1.96*se:.4f} to {pooled+1.96*se:.4f}",
            'i2': f"{I2:.1f}", 'Q': Q
        })
    return results

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze():
    if 'file' not in request.files:
        return render_template('index.html', error="Tidak ada file yang diupload")
    
    file = request.files['file']
    if file.filename == '':
        return render_template('index.html', error="Nama file kosong")
    
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
    file.save(filepath)
    
    try:
        df = load_data(filepath)
        
        pooled, se, tau2, Q, I2 = random_effects(df['effect_value'], df['se'])
        egger = egger_test(df)
        
        # Generate plots
        forest_plot(df, pooled, se, f"Forest plot (k={len(df)})", os.path.join(app.config['OUTPUT_FOLDER'], 'forest_plot.png'))
        funnel_plot(df, os.path.join(app.config['OUTPUT_FOLDER'], 'funnel_plot.png'))
        
        # Summary
        summary = f"""Meta-analysis Summary
====================
Studies included: {len(df)}
Pooled effect (random effects): {pooled:.4f}
95% CI: [{pooled-1.96*se:.4f}, {pooled+1.96*se:.4f}]
Tau2: {tau2:.4f}
Q: {Q:.2f} (df={len(df)-1}, p={1-stats.chi2.cdf(Q, len(df)-1):.4f})
I2: {I2:.1f}%
Egger's test p: {egger['p_value']:.4f}
"""
        with open(os.path.join(app.config['OUTPUT_FOLDER'], 'summary.txt'), 'w') as f:
            f.write(summary)
        
        results = {
            'pooled_effect': f"{pooled:.4f}",
            'ci': f"{pooled-1.96*se:.4f} to {pooled+1.96*se:.4f}",
            'i2': f"{I2:.1f}",
            'k': len(df),
            'tau2': f"{tau2:.4f}",
            'q': f"{Q:.2f}",
            'q_df': len(df)-1,
            'q_p': f"{1-stats.chi2.cdf(Q, len(df)-1):.4f}",
            'egger_p': f"{egger['p_value']:.4f}",
            'egger_p_float': egger['p_value'],
            'subgroups': []
        }
        
        # Subgroup if 'group' column exists
        if 'group' in df.columns and df['group'].notna().any():
            subgroups = subgroup_analysis(df, 'group')
            results['subgroups'] = subgroups
            # Save subgroup CSV
            pd.DataFrame(subgroups).to_csv(os.path.join(app.config['OUTPUT_FOLDER'], 'subgroup_results.csv'), index=False)
        
        return render_template('index.html', results=results, success="Analisis berhasil!")
    
    except Exception as e:
        return render_template('index.html', error=f"Error: {str(e)}")

@app.route('/output/<filename>')
def serve_output(filename):
    return send_from_directory(app.config['OUTPUT_FOLDER'], filename)

@app.route('/static/<filename>')
def serve_static(filename):
    return send_from_directory('static', filename)

@app.route('/download/<filename>')
def download(filename):
    return send_from_directory(app.config['OUTPUT_FOLDER'], filename, as_attachment=True)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)