"""
İnteraktif Görselleştirici ve Raporlama Modülü (Interactive Visualizer).

Bu modül, Transformer ve modern LLM bileşenlerini görselleştirmek için
modern, tek dosyalık interaktif HTML panelleri (Dashboards) ve grafikler üretir:
1. Dikkat Haritaları ve Bellek Eğrileri (MHA vs GQA vs MQA vs DeepSeek MLA)
2. Seyrek Uzmanlar Karışımı (MoE - Top-2 Routing & Aux Loss)
3. Post-Training INT8 Kuantizasyonu ve SQNR Analitiği
4. Spekülatif Kod Çözme ve Rejection Sampling Doğrulaması
5. LoRA (PEFT) Parametre Verimliliği ve Ağırlık Birleştirme
6. Doğrudan Tercih Optimizasyonu (DPO), MTP ve YaRN Uzun Bağlam Mimarisi
"""

import json
from typing import List, Dict, Any, Optional
import torch


def generate_html_dashboard(
    title: str = "Transformer & Modern Frontier LLM Mimarileri - İnteraktif Panel",
    memory_data: Optional[Dict[str, Any]] = None,
    output_path: str = "dashboard.html",
) -> str:
    """
    Kapsamlı ve duyarlı bir HTML/CSS/JS görselleştirme panosu üretir.
    """
    if memory_data is None:
        seq_lens = [512, 1024, 2048, 4096, 8192, 16384, 32768]
        # 32 katman, 32 baş, d_k=128, FP16 (2 bayt)
        d_k = 128
        n_layers = 32
        mha_mb = [(2 * 2 * 32 * d_k * n_layers * s) / (1024 * 1024) for s in seq_lens]
        gqa_mb = [(2 * 2 * 8 * d_k * n_layers * s) / (1024 * 1024) for s in seq_lens]
        mqa_mb = [(2 * 2 * 1 * d_k * n_layers * s) / (1024 * 1024) for s in seq_lens]
        # DeepSeek MLA: d_c=512, d_r=64 (Katman ve token başına (512 + 64) * 2 bayt)
        mla_mb = [(2 * (512 + 64) * n_layers * s) / (1024 * 1024) for s in seq_lens]

        memory_data = {
            "seq_lens": seq_lens,
            "mha": [round(x, 1) for x in mha_mb],
            "gqa": [round(x, 1) for x in gqa_mb],
            "mqa": [round(x, 1) for x in mqa_mb],
            "mla": [round(x, 1) for x in mla_mb],
        }

    html_content = f"""<!DOCTYPE html>
<html lang="tr">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{title}</title>
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <style>
        :root {{
            --bg-primary: #0d1117;
            --bg-secondary: #161b22;
            --bg-tertiary: #21262d;
            --text-main: #f0f6fc;
            --text-muted: #8b949e;
            --accent-blue: #58a6ff;
            --accent-purple: #bc8cff;
            --accent-green: #3fb950;
            --accent-orange: #d29922;
            --accent-red: #f85149;
            --accent-cyan: #39c5bb;
            --border: #30363d;
        }}
        * {{
            box-sizing: border-box;
            margin: 0;
            padding: 0;
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
        }}
        body {{
            background-color: var(--bg-primary);
            color: var(--text-main);
            padding: 2rem;
            line-height: 1.6;
        }}
        header {{
            text-align: center;
            margin-bottom: 2.5rem;
            padding-bottom: 1.5rem;
            border-bottom: 1px solid var(--border);
        }}
        h1 {{
            font-size: 2.2rem;
            color: var(--accent-blue);
            margin-bottom: 0.5rem;
        }}
        .subtitle {{
            color: var(--text-muted);
            font-size: 1.1rem;
        }}
        .grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(460px, 1fr));
            gap: 1.5rem;
            margin-bottom: 2rem;
        }}
        .card {{
            background: var(--bg-secondary);
            border: 1px solid var(--border);
            border-radius: 8px;
            padding: 1.5rem;
            box-shadow: 0 4px 12px rgba(0,0,0,0.3);
        }}
        .card h2 {{
            font-size: 1.3rem;
            color: var(--accent-purple);
            margin-bottom: 1rem;
            display: flex;
            align-items: center;
            gap: 0.5rem;
        }}
        .formula-box {{
            background: var(--bg-tertiary);
            padding: 0.8rem;
            border-radius: 6px;
            font-family: monospace;
            color: #7ee787;
            margin: 0.8rem 0;
            overflow-x: auto;
            border-left: 3px solid var(--accent-green);
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin-top: 1rem;
        }}
        th, td {{
            padding: 0.75rem;
            text-align: left;
            border-bottom: 1px solid var(--border);
        }}
        th {{
            background: var(--bg-tertiary);
            color: var(--accent-blue);
        }}
        .badge {{
            display: inline-block;
            padding: 0.2rem 0.6rem;
            border-radius: 12px;
            font-size: 0.8rem;
            font-weight: 600;
        }}
        .badge-green {{ background: rgba(63, 185, 80, 0.2); color: #3fb950; }}
        .badge-purple {{ background: rgba(188, 140, 255, 0.2); color: #bc8cff; }}
        .badge-orange {{ background: rgba(210, 153, 34, 0.2); color: #d29922; }}
        .badge-blue {{ background: rgba(88, 166, 255, 0.2); color: #58a6ff; }}
        .badge-cyan {{ background: rgba(57, 197, 187, 0.2); color: #39c5bb; }}
        .chart-container {{
            position: relative;
            height: 320px;
            width: 100%;
        }}
    </style>
</head>
<body>
    <header>
        <h1>⚡ {title}</h1>
        <p class="subtitle">Vaswani (2017) Temel Taşından 2026 Sınır LLM Teknolojilerine (MoE, MLA, DPO, LoRA, MTP, YaRN) Bütüncül Araştırma Paneli</p>
    </header>

    <div class="grid">
        <!-- Kart 1: KV-Cache Bellek Tasarrufu Grafiği (MHA vs GQA vs MQA vs DeepSeek MLA) -->
        <div class="card">
            <h2>📊 KV-Cache Bellek Ölçeklemesi (MHA vs GQA vs MQA vs DeepSeek MLA)</h2>
            <p style="color: var(--text-muted); font-size: 0.9rem;">
                70B Sınıfı Modelde (32 Katman, 32 Baş, FP16) Sekans Uzunluğuna Göre Bellek Tüketimi (MB):
            </p>
            <div class="chart-container">
                <canvas id="kvCacheChart"></canvas>
            </div>
        </div>

        <!-- Kart 2: Mimari Karşılaştırma Matrisi -->
        <div class="card">
            <h2>🏛️ Modern Dikkat ve Çıkarım Mimarileri</h2>
            <table>
                <thead>
                    <tr>
                        <th>Mimari</th>
                        <th>KV Temsili</th>
                        <th>Bellek Tasarrufu</th>
                        <th>Öncü Modeller</th>
                    </tr>
                </thead>
                <tbody>
                    <tr>
                        <td><strong>MHA</strong> (Orijinal)</td>
                        <td>H Baş (Tam Boyut)</td>
                        <td><span class="badge badge-orange">0% (Referans)</span></td>
                        <td>Vaswani 2017, GPT-3</td>
                    </tr>
                    <tr>
                        <td><strong>GQA</strong> (Gruplanmış)</td>
                        <td>G Baş (H / 8)</td>
                        <td><span class="badge badge-green">%75 Tasarruf</span></td>
                        <td>LLaMA-3, Mistral 7B</td>
                    </tr>
                    <tr>
                        <td><strong>MQA</strong> (Tekil Baş)</td>
                        <td>1 Baş Paylaşımlı</td>
                        <td><span class="badge badge-green">%96.8 Tasarruf</span></td>
                        <td>PaLM, Falcon 40B</td>
                    </tr>
                    <tr>
                        <td><strong>DeepSeek MLA</strong></td>
                        <td>Sıkıştırılmış c_t^KV + Ayrık RoPE</td>
                        <td><span class="badge badge-cyan">%92.2 Tasarruf (Full MHA Kalitesi)</span></td>
                        <td>DeepSeek-V2, DeepSeek-V3</td>
                    </tr>
                    <tr>
                        <td><strong>Sparse MoE</strong></td>
                        <td>Top-2 / Top-8 Uzman Yönlendirme</td>
                        <td><span class="badge badge-purple">Sabit FLOPs, Devasa Kapasite</span></td>
                        <td>Mixtral 8x7B, DeepSeek-V3</td>
                    </tr>
                </tbody>
            </table>
        </div>

        <!-- Kart 3: Seyrek MoE ve Sınır Teknolojileri -->
        <div class="card">
            <h2>🧩 Seyrek Uzmanlar Karışımı (MoE) ve Dengeleme Formülleri</h2>
            <div>
                <strong>Top-K Yönlendirici Skorlama:</strong>
                <div class="formula-box">
                    H(x) = x * W_g + eps,   P(x)_i = exp(H(x)_i) / sum_{{j in TopK}}(exp(H(x)_j))
                </div>
            </div>
            <div>
                <strong>Yardımcı Yük Dengeleme Kaybı (Aux Loss):</strong>
                <div class="formula-box">
                    L_aux = alpha * N * sum_{{i=1}}^N (f_i * P_i)   [f_i: Token Oranı, P_i: Ortalama Olasılık]
                </div>
            </div>
            <div>
                <strong>Yönlendirici Z-Kaybı (Router Z-Loss):</strong>
                <div class="formula-box">
                    L_z = beta * (1/T) * sum_{{t=1}}^T ( log^2( sum_{{i=1}}^N exp(H(x)_{{t,i}}) ) )
                </div>
            </div>
        </div>

        <!-- Kart 4: Kuantizasyon ve Spekülatif Çıkarım -->
        <div class="card">
            <h2>⚡ INT8 Kuantizasyon & Spekülatif Kod Çözme</h2>
            <div>
                <strong>Simetrik INT8 AbsMax Kuantizasyonu:</strong>
                <div class="formula-box">
                    scale = 127.0 / max(|W|),   q = clamp(round(W * scale), -128, 127)  [%75 VRAM Tasarrufu]
                </div>
            </div>
            <div>
                <strong>Spekülatif Çıkarım Reddetmeli Örnekleme (Rejection Sampling):</strong>
                <div class="formula-box">
                    Kabul Şartı: r ~ U(0, 1) &lt; min(1, P_target(x) / P_draft(x))<br>
                    Red Durumunda Düzeltme: x ~ norm(max(0, P_target(x) - P_draft(x)))
                </div>
            </div>
            <table>
                <thead>
                    <tr>
                        <th>Optimizasyon</th>
                        <th>Hızlanma / Tasarruf</th>
                        <th>Sayısal Doğruluk</th>
                    </tr>
                </thead>
                <tbody>
                    <tr>
                        <td><strong>INT8 PTQ</strong></td>
                        <td>4x Bellek Küçülmesi</td>
                        <td>SQNR &gt; 45 dB (Kayıpsız)</td>
                    </tr>
                    <tr>
                        <td><strong>Speculative Decoding</strong></td>
                        <td>2x - 3.5x Çıkarım Hızı</td>
                        <td>%100 Matematiksel Olarak Eşit</td>
                    </tr>
                </tbody>
            </table>
        </div>

        <!-- Kart 5: LoRA (PEFT) & Ağırlık Birleştirme -->
        <div class="card">
            <h2>🎯 LoRA (Low-Rank Adaptation) & Parametre Verimliliği</h2>
            <div>
                <strong>Düşük Dereceli İnce Ayar Formülü:</strong>
                <div class="formula-box">
                    h = W_0 * x + (alpha / r) * (B * A) * x   [A ~ N(0, sigma^2), B = 0]
                </div>
            </div>
            <div>
                <strong>Çıkarımda Ağırlık Birleştirme (Zero-Latency Merging):</strong>
                <div class="formula-box">
                    W_merged = W_0 + (alpha / r) * (B * A)   [Ek FLOPs = 0, Ek Gecikme = 0 ms]
                </div>
            </div>
            <table>
                <thead>
                    <tr>
                        <th>Model Boyutu</th>
                        <th>Tam İnce Ayar Parametre</th>
                        <th>LoRA (r=8) Parametre</th>
                        <th>Eğitilebilir Oran</th>
                    </tr>
                </thead>
                <tbody>
                    <tr>
                        <td><strong>7B LLM</strong></td>
                        <td>7,000,000,000</td>
                        <td>16,000,000</td>
                        <td><span class="badge badge-green">%0.23 (437x Az)</span></td>
                    </tr>
                    <tr>
                        <td><strong>70B LLM</strong></td>
                        <td>70,000,000,000</td>
                        <td>65,000,000</td>
                        <td><span class="badge badge-green">%0.09 (1076x Az)</span></td>
                    </tr>
                </tbody>
            </table>
        </div>

        <!-- Kart 6: DPO, MTP & YaRN Uzun Bağlam -->
        <div class="card">
            <h2>🧠 DPO Tercih Hizalama & MTP Çoklu Token</h2>
            <div>
                <strong>Doğrudan Tercih Optimizasyonu (DPO):</strong>
                <div class="formula-box">
                    L_DPO = -E[ log sigma( beta * log(pi(y_w)/ref(y_w)) - beta * log(pi(y_l)/ref(y_l)) ) ]
                </div>
            </div>
            <div>
                <strong>Çoklu Token Tahmini (Multi-Token Prediction - MTP):</strong>
                <div class="formula-box">
                    L_MTP = L_NTP + sum_{{k=1}}^{{M-1}} lambda_k * L_k   [t+1, t+2, ..., t+M Eşzamanlı]
                </div>
            </div>
            <div>
                <strong>YaRN Frekans Bandı Enterpolasyonu (128K Context):</strong>
                <div class="formula-box">
                    Yüksek Frekans: scale=1.0 (Ekstrapolasyon) | Düşük Frekans: scale=1/s (İnterpolasyon)
                </div>
            </div>
        </div>
    </div>

    <script>
        const ctx = document.getElementById('kvCacheChart').getContext('2d');
        const memoryData = {json.dumps(memory_data)};

        new Chart(ctx, {{
            type: 'line',
            data: {{
                labels: memoryData.seq_lens.map(s => s + ' Tok'),
                datasets: [
                    {{
                        label: 'Standart MHA (32 KV Heads)',
                        data: memoryData.mha,
                        borderColor: '#f85149',
                        backgroundColor: 'rgba(248, 81, 73, 0.1)',
                        borderWidth: 2,
                        tension: 0.3
                    }},
                    {{
                        label: 'GQA (8 KV Heads - LLaMA-3)',
                        data: memoryData.gqa,
                        borderColor: '#3fb950',
                        backgroundColor: 'rgba(63, 185, 80, 0.1)',
                        borderWidth: 2,
                        tension: 0.3
                    }},
                    {{
                        label: 'DeepSeek MLA (Compressed Latent)',
                        data: memoryData.mla,
                        borderColor: '#39c5bb',
                        backgroundColor: 'rgba(57, 197, 187, 0.15)',
                        borderWidth: 3,
                        tension: 0.3
                    }},
                    {{
                        label: 'MQA (1 KV Head - PaLM)',
                        data: memoryData.mqa,
                        borderColor: '#58a6ff',
                        backgroundColor: 'rgba(88, 166, 255, 0.1)',
                        borderWidth: 2,
                        tension: 0.3
                    }}
                ]
            }},
            options: {{
                responsive: true,
                maintainAspectRatio: false,
                plugins: {{
                    legend: {{
                        labels: {{ color: '#f0f6fc' }}
                    }}
                }},
                scales: {{
                    x: {{
                        grid: {{ color: '#30363d' }},
                        ticks: {{ color: '#8b949e' }}
                    }},
                    y: {{
                        title: {{ display: true, text: 'Bellek (MB)', color: '#8b949e' }},
                        grid: {{ color: '#30363d' }},
                        ticks: {{ color: '#8b949e' }}
                    }}
                }}
            }}
        }});
    </script>
</body>
</html>
"""
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html_content)

    return output_path
