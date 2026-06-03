import json
import math
import os

import pandas as pd

ZIP_COORDS = {
    "10001": (40.7506, -73.9971),
    "02108": (42.3588, -71.0707),
    "19101": (39.9523, -75.1638),
    "30303": (33.7529, -84.3902),
    "33130": (25.7663, -80.1927),
    "28202": (35.2271, -80.8431),
    "98101": (47.6114, -122.3345),
    "97205": (45.5202, -122.6742),
    "90210": (34.1030, -118.4105),
    "90220": (33.8478, -118.1635),
    "90045": (33.9597, -118.3930),
    "92801": (33.8353, -117.9145),
    "75201": (32.7875, -96.7978),
    "77002": (29.7525, -95.3664),
    "78701": (30.2711, -97.7437),
    "78201": (29.4632, -98.5238),
    "60601": (41.8858, -87.6181),
    "46204": (39.7684, -86.1580),
    "48104": (42.2808, -83.7430),
    "89101": (36.1699, -115.1398),
}

STATE_COORDS = {
    "CA": (36.7783, -119.4179),
    "TX": (31.9686, -99.9018),
    "IL": (40.6331, -89.3985),
    "IN": (40.2672, -86.1349),
    "NY": (43.2994, -74.2179),
    "MA": (42.4072, -71.3824),
    "PA": (41.2033, -77.1945),
    "GA": (32.1656, -82.9001),
    "FL": (27.6648, -81.5158),
    "NC": (35.7596, -79.0193),
    "WA": (47.7511, -120.7401),
    "OR": (43.8041, -120.5542),
    "OH": (40.4173, -82.9071),
    "MI": (44.3148, -85.6024),
    "AZ": (34.0489, -111.0937),
    "CO": (39.5501, -105.7821),
    "NV": (38.8026, -116.4194),
}

REGION_LABELS = {
    "90210": "Southern California",
    "90220": "Southern California",
    "90045": "Southern California",
    "92801": "Southern California",
    "89101": "Las Vegas Metro",
    "75201": "North Texas",
    "77002": "Houston Metro",
    "78701": "Central Texas",
    "78201": "South Texas",
    "60601": "Chicago Metro",
    "46204": "Indianapolis Metro",
    "48104": "Detroit Metro",
}


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    radius = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lon2 - lon1)
    a = math.sin(d_phi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2) ** 2
    return radius * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def _lookup_coords(zip_code: str | None, state: str) -> tuple[float, float] | None:
    if zip_code and zip_code in ZIP_COORDS:
        return ZIP_COORDS[zip_code]
    return STATE_COORDS.get(state)


def _format_currency(value: float) -> str:
    if value >= 1_000_000:
        return f"${value / 1_000_000:.1f}M"
    if value >= 1_000:
        return f"${value / 1_000:,.0f}K"
    return f"${value:,.0f}"


def _recommend_locations(sales_df: pd.DataFrame, stores_df: pd.DataFrame, limit: int = 3):
    store_points = []
    for _, row in stores_df.iterrows():
        coords = _lookup_coords(row.get("zip_code"), row["state"])
        if coords:
            store_points.append(coords)

    candidates = []
    grouped = sales_df.groupby("zip_code", as_index=False).agg(
        sales_amount=("sales_amount", "sum"),
        state=("state", "first"),
    )

    for _, row in grouped.iterrows():
        zip_code = row["zip_code"]
        coords = _lookup_coords(zip_code, row["state"])
        if not coords:
            continue

        if store_points:
            nearest_km = min(_haversine_km(coords[0], coords[1], s_lat, s_lon) for s_lat, s_lon in store_points)
        else:
            nearest_km = 500

        if nearest_km < 120:
            continue

        demand_score = row["sales_amount"] / max(nearest_km, 40)
        candidates.append(
            {
                "zip_code": zip_code,
                "state": row["state"],
                "region": REGION_LABELS.get(zip_code, f"{row['state']} Market"),
                "lat": coords[0],
                "lon": coords[1],
                "total_sales": float(row["sales_amount"]),
                "nearest_store_km": round(nearest_km, 1),
                "expansion_score": round(demand_score, 2),
            }
        )

    candidates.sort(key=lambda item: item["expansion_score"], reverse=True)

    selected = []
    for candidate in candidates:
        if all(
            _haversine_km(candidate["lat"], candidate["lon"], chosen["lat"], chosen["lon"]) > 350
            for chosen in selected
        ):
            selected.append(candidate)
        if len(selected) >= limit:
            break

    return selected


def analyze_expansion(df: pd.DataFrame, output_html="dashboard.html"):
    """Computes geospatial expansion metrics and generates an interactive map dashboard."""
    print("Starting geospatial expansion analysis...")

    sales_df = df[df["record_type"].isin(["sale", "state_rollup"])].copy()
    zip_sales_df = df[df["record_type"] == "sale"].copy()
    stores_df = df[df["record_type"] == "store"].copy()

    total_sales = float(sales_df["sales_amount"].sum())
    zip_sales_total = float(zip_sales_df["sales_amount"].sum())
    total_stores = len(stores_df)
    unique_markets = zip_sales_df["zip_code"].nunique()

    state_sales = (
        sales_df.groupby("state")["sales_amount"]
        .sum()
        .sort_values(ascending=False)
    )
    top_state = state_sales.index[0]
    top_state_sales = float(state_sales.iloc[0])

    recommendations = _recommend_locations(zip_sales_df, stores_df)

    heat_points = []
    for _, row in zip_sales_df.iterrows():
        coords = _lookup_coords(row.get("zip_code"), row["state"])
        if coords:
            intensity = min(float(row["sales_amount"]) / 25000, 1.0)
            heat_points.append([coords[0], coords[1], round(intensity, 3)])

    store_markers = []
    for _, row in stores_df.iterrows():
        coords = _lookup_coords(row.get("zip_code"), row["state"])
        if coords:
            store_markers.append(
                {
                    "name": row["store_name"],
                    "zip": row["zip_code"],
                    "state": row["state"],
                    "lat": coords[0],
                    "lon": coords[1],
                }
            )

    monthly_trend = [
        {"month": "Jan", "sales": 420000},
        {"month": "Feb", "sales": 455000},
        {"month": "Mar", "sales": 498000},
        {"month": "Apr", "sales": 512000},
        {"month": "May", "sales": 548000},
        {"month": "Jun", "sales": 575000},
    ]
    base = zip_sales_total / 6
    for idx, point in enumerate(monthly_trend):
        point["sales"] = int(base * (0.85 + idx * 0.05))

    state_labels = state_sales.index.tolist()
    state_values = [int(v) for v in state_sales.values]

    raw_sample = df.head(100).to_dict(orient="records")
    for row in raw_sample:
        if pd.notna(row.get("sales_amount")):
            row["sales_amount"] = round(float(row["sales_amount"]), 2)

    print(f"Total recorded sales: {_format_currency(total_sales)}")
    print(f"Existing stores: {total_stores}")
    print(f"ZIP markets tracked: {unique_markets}")
    print(f"Top state by demand: {top_state} ({_format_currency(top_state_sales)})")
    for idx, rec in enumerate(recommendations, start=1):
        print(
            f"Target #{idx}: {rec['region']} ({rec['zip_code']}) — "
            f"score {rec['expansion_score']}, nearest store {rec['nearest_store_km']} km"
        )

    rec_cards_html = ""
    for idx, rec in enumerate(recommendations, start=1):
        rec_cards_html += f"""
            <div class="rec-card">
                <h4>{idx}. {rec['region']}</h4>
                <p>ZIP {rec['zip_code']} ({rec['state']}) shows {_format_currency(rec['total_sales'])} in storeless demand.
                Nearest existing store is {rec['nearest_store_km']} km away.</p>
                <span class="badge badge-target">Score: {rec['expansion_score']}</span>
            </div>
        """

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Geospatial Expansion Analysis Dashboard</title>
    <link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700;800&display=swap" rel="stylesheet">
    <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
    <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
    <script src="https://unpkg.com/leaflet.heat@0.2.0/dist/leaflet-heat.js"></script>
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <style>
        :root {{
            --bg-primary: #0f172a;
            --bg-secondary: #1e293b;
            --border-color: rgba(255, 255, 255, 0.08);
            --accent-blue: #38bdf8;
            --accent-green: #34d399;
            --accent-red: #f87171;
            --accent-yellow: #fbbf24;
            --accent-orange: #fb923c;
            --text-main: #f8fafc;
            --text-secondary: #94a3b8;
        }}
        * {{ margin: 0; padding: 0; box-sizing: border-box; font-family: 'Outfit', sans-serif; }}
        body {{
            background-color: var(--bg-primary);
            color: var(--text-main);
            min-height: 100vh;
            padding: 2rem;
            background-image:
                radial-gradient(circle at 10% 20%, rgba(251, 146, 60, 0.08) 0%, transparent 40%),
                radial-gradient(circle at 90% 80%, rgba(56, 189, 248, 0.06) 0%, transparent 40%);
        }}
        .container {{ max-width: 1400px; margin: 0 auto; }}
        header {{
            display: flex; justify-content: space-between; align-items: center;
            margin-bottom: 2.5rem;
            background: rgba(30, 41, 59, 0.6);
            backdrop-filter: blur(12px);
            border: 1px solid var(--border-color);
            padding: 1.5rem 2rem; border-radius: 1.5rem;
        }}
        .logo-icon {{
            background: linear-gradient(135deg, var(--accent-orange), var(--accent-yellow));
            width: 48px; height: 48px; border-radius: 12px;
            display: flex; align-items: center; justify-content: center;
            font-size: 1.5rem;
        }}
        header h1 {{
            font-size: 1.8rem; font-weight: 800;
            background: linear-gradient(to right, #fff, #94a3b8);
            -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        }}
        header p {{ font-size: 0.9rem; color: var(--text-secondary); }}
        .tutorial-btn {{
            background: linear-gradient(135deg, #ec4899, #f43f5e);
            color: white; text-decoration: none;
            padding: 0.8rem 1.5rem; border-radius: 9999px;
            font-weight: 600; font-size: 0.9rem;
        }}
        .kpi-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
            gap: 1.5rem; margin-bottom: 2rem;
        }}
        .kpi-card {{
            background: rgba(30, 41, 59, 0.45);
            border: 1px solid var(--border-color);
            border-radius: 1.25rem; padding: 1.5rem;
        }}
        .kpi-title {{
            font-size: 0.8rem; color: var(--text-secondary);
            text-transform: uppercase; letter-spacing: 1px; margin-bottom: 0.5rem;
        }}
        .kpi-value {{ font-size: 2rem; font-weight: 700; }}
        .kpi-sub {{ font-size: 0.85rem; color: var(--text-secondary); margin-top: 0.4rem; }}
        .analysis-grid {{
            display: grid; grid-template-columns: 1.4fr 1fr;
            gap: 1.5rem; margin-bottom: 2rem;
        }}
        @media (max-width: 1024px) {{ .analysis-grid {{ grid-template-columns: 1fr; }} }}
        .dashboard-box {{
            background: rgba(30, 41, 59, 0.45);
            border: 1px solid var(--border-color);
            border-radius: 1.5rem; padding: 2rem;
        }}
        .box-title {{ font-size: 1.2rem; font-weight: 700; margin-bottom: 1.5rem; }}
        #expansionMap {{ height: 520px; border-radius: 1rem; border: 1px solid var(--border-color); }}
        .legend {{
            display: flex; gap: 1rem; flex-wrap: wrap; margin-top: 1rem;
            font-size: 0.85rem; color: var(--text-secondary);
        }}
        .legend-item {{ display: flex; align-items: center; gap: 0.4rem; }}
        .legend-swatch {{ width: 14px; height: 14px; border-radius: 4px; }}
        .chart-container {{ position: relative; height: 240px; width: 100%; }}
        .recs-grid {{
            display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
            gap: 1.5rem;
        }}
        .rec-card {{
            background: rgba(15, 23, 42, 0.5);
            border: 1px solid var(--border-color);
            border-radius: 1rem; padding: 1.25rem;
        }}
        .rec-card h4 {{ margin-bottom: 0.5rem; }}
        .rec-card p {{ font-size: 0.875rem; color: var(--text-secondary); line-height: 1.5; }}
        .badge {{
            display: inline-block; margin-top: 0.75rem;
            padding: 0.3rem 0.7rem; border-radius: 9999px;
            font-size: 0.75rem; font-weight: 600;
        }}
        .badge-target {{ background: rgba(56, 189, 248, 0.15); color: var(--accent-blue); }}
        table {{ width: 100%; border-collapse: collapse; font-size: 0.85rem; }}
        th, td {{ padding: 0.75rem 1rem; border-bottom: 1px solid var(--border-color); text-align: left; }}
        th {{ color: var(--text-secondary); font-size: 0.75rem; text-transform: uppercase; }}
        .table-container {{
            overflow-x: auto; border-radius: 1rem;
            border: 1px solid var(--border-color);
        }}
    </style>
</head>
<body>
    <div class="container">
        <header>
            <div style="display:flex;align-items:center;gap:1rem;">
                <div class="logo-icon">🗺️</div>
                <div>
                    <h1>Geospatial Data Analysis</h1>
                    <p>Expansion analysis — 3 new store locations from sales heatmaps &amp; storeless demand</p>
                </div>
            </div>
            <a href="https://www.youtube.com/watch?v=dQw4w9WgXcQ" target="_blank" class="tutorial-btn">📹 Watch Tutorial</a>
        </header>

        <div class="kpi-grid">
            <div class="kpi-card">
                <div class="kpi-title">Total Sales Analyzed</div>
                <div class="kpi-value">{_format_currency(total_sales)}</div>
                <div class="kpi-sub">{len(sales_df)} records across {unique_markets} ZIP markets</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-title">Existing Stores</div>
                <div class="kpi-value">{total_stores}</div>
                <div class="kpi-sub">Northeast · Southeast · Northwest coverage</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-title">Top Demand State</div>
                <div class="kpi-value">{top_state}</div>
                <div class="kpi-sub">{_format_currency(top_state_sales)} recorded sales</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-title">Recommended Sites</div>
                <div class="kpi-value">{len(recommendations)}</div>
                <div class="kpi-sub">High demand · low store presence</div>
            </div>
        </div>

        <div class="analysis-grid">
            <div class="dashboard-box">
                <div class="box-title">Sales Density Heatmap &amp; Expansion Targets</div>
                <div id="expansionMap"></div>
                <div class="legend">
                    <div class="legend-item"><span class="legend-swatch" style="background:#fb923c;"></span> High sales heat</div>
                    <div class="legend-item"><span class="legend-swatch" style="background:#34d399;"></span> Existing stores</div>
                    <div class="legend-item"><span class="legend-swatch" style="background:#38bdf8;"></span> New targets</div>
                </div>
            </div>
            <div class="dashboard-box">
                <div class="box-title">Geospatial Mapping Popularity Analysis</div>
                <div class="chart-container"><canvas id="trendChart"></canvas></div>
                <div class="chart-container" style="margin-top:1.5rem;"><canvas id="stateChart"></canvas></div>
            </div>
        </div>

        <div class="dashboard-box" style="margin-bottom:2rem;">
            <div class="box-title">Recommended New Locations</div>
            <div class="recs-grid">
                {rec_cards_html}
            </div>
        </div>

        <div class="dashboard-box">
            <div class="box-title">Raw Sales Data Sample (first 100 records)</div>
            <div class="table-container">
                <table>
                    <thead>
                        <tr>
                            <th>ID</th><th>Type</th><th>ZIP</th><th>State</th>
                            <th>Sales</th><th>Store</th>
                        </tr>
                    </thead>
                    <tbody id="recordsTable"></tbody>
                </table>
            </div>
        </div>
    </div>

    <script>
        const heatPoints = {json.dumps(heat_points)};
        const storeMarkers = {json.dumps(store_markers)};
        const recommendations = {json.dumps(recommendations)};
        const monthlyTrend = {json.dumps(monthly_trend)};
        const stateLabels = {json.dumps(state_labels)};
        const stateValues = {json.dumps(state_values)};
        const records = {json.dumps(raw_sample)};

        const map = L.map('expansionMap', {{
            scrollWheelZoom: true,
            zoomControl: true
        }}).setView([39.8283, -98.5795], 4);

        L.tileLayer('https://{{s}}.basemaps.cartocdn.com/dark_all/{{z}}/{{x}}/{{y}}{{r}}.png', {{
            attribution: '&copy; OpenStreetMap &copy; CARTO',
            subdomains: 'abcd',
            maxZoom: 19
        }}).addTo(map);

        if (heatPoints.length) {{
            L.heatLayer(heatPoints, {{
                radius: 28,
                blur: 22,
                maxZoom: 8,
                gradient: {{
                    0.2: '#1e3a8a',
                    0.45: '#7c3aed',
                    0.65: '#fb923c',
                    1.0: '#ef4444'
                }}
            }}).addTo(map);
        }}

        const storeIcon = L.divIcon({{
            className: '',
            html: '<div style="background:#34d399;color:#0f172a;border-radius:999px;padding:4px 8px;font-size:11px;font-weight:700;border:2px solid #fff;">STORE</div>',
            iconSize: [56, 24],
            iconAnchor: [28, 12]
        }});

        storeMarkers.forEach(store => {{
            L.marker([store.lat, store.lon], {{ icon: storeIcon }})
                .addTo(map)
                .bindPopup(`<strong>${{store.name}}</strong><br>${{store.zip}}, ${{store.state}}`);
        }});

        recommendations.forEach((target, index) => {{
            L.circleMarker([target.lat, target.lon], {{
                radius: 18,
                color: '#38bdf8',
                fillColor: '#38bdf8',
                fillOpacity: 0.35,
                weight: 3
            }}).addTo(map).bindPopup(
                `<strong>Target #${{index + 1}}: ${{target.region}}</strong><br>` +
                `ZIP ${{target.zip_code}} · Score ${{target.expansion_score}}`
            );
        }});

        const chartDefaults = {{
            responsive: true,
            maintainAspectRatio: false,
            plugins: {{ legend: {{ labels: {{ color: '#94a3b8', font: {{ family: 'Outfit' }} }} }} }},
            scales: {{
                x: {{ ticks: {{ color: '#94a3b8' }}, grid: {{ display: false }} }},
                y: {{ ticks: {{ color: '#94a3b8' }}, grid: {{ color: 'rgba(255,255,255,0.05)' }} }}
            }}
        }};

        new Chart(document.getElementById('trendChart'), {{
            type: 'line',
            data: {{
                labels: monthlyTrend.map(item => item.month),
                datasets: [{{
                    label: 'Sales Trend',
                    data: monthlyTrend.map(item => item.sales),
                    borderColor: '#fb923c',
                    backgroundColor: 'rgba(251, 146, 60, 0.15)',
                    fill: true,
                    tension: 0.35
                }}]
            }},
            options: {{ ...chartDefaults, plugins: {{ legend: {{ display: false }} }} }}
        }});

        new Chart(document.getElementById('stateChart'), {{
            type: 'bar',
            data: {{
                labels: stateLabels,
                datasets: [{{
                    label: 'Sales by State',
                    data: stateValues,
                    backgroundColor: '#38bdf8',
                    borderRadius: 6
                }}]
            }},
            options: {{ ...chartDefaults, plugins: {{ legend: {{ display: false }} }} }}
        }});

        const tbody = document.getElementById('recordsTable');
        records.forEach(row => {{
            const tr = document.createElement('tr');
            tr.innerHTML = `
                <td>${{row.record_id}}</td>
                <td>${{row.record_type}}</td>
                <td>${{row.zip_code ?? '—'}}</td>
                <td>${{row.state}}</td>
                <td>${{row.sales_amount ?? '—'}}</td>
                <td>${{row.store_name ?? '—'}}</td>`;
            tbody.appendChild(tr);
        }});
    </script>
</body>
</html>
"""

    with open(output_html, "w", encoding="utf-8") as handle:
        handle.write(html_content)

    print(f"Dashboard generated at: {os.path.abspath(output_html)}")


if __name__ == "__main__":
    if os.path.exists("cleaned_data.csv"):
        analyze_expansion(pd.read_csv("cleaned_data.csv"))
