"""
╔══════════════════════════════════════════════════════════════════════════════╗
║   TABLEAU DE BORD CLIMATIQUE — ERA5 / CDS Copernicus                        ║
║   Zone : 30-38°N / 7°W-15°E  |  Période : 1990-2026                         ║
╚══════════════════════════════════════════════════════════════════════════════╝
    python app.py  →  http://127.0.0.1:8050
"""

# ══════════════════════════════════════════════════════════════════════════════
# §1  IMPORTS
# ══════════════════════════════════════════════════════════════════════════════
import warnings
warnings.filterwarnings("ignore")

import numpy  as np
import pandas as pd
import plotly.express       as px
import plotly.graph_objects as go
from dash import Dash, Input, Output, dcc, html, callback

# ══════════════════════════════════════════════════════════════════════════════
# §2  CHARGEMENT DES DONNÉES
# ══════════════════════════════════════════════════════════════════════════════
print("⏳  Chargement era5_data.parquet …")
DF_RAW = pd.read_parquet("era5_data.parquet")
DF_RAW["date"] = pd.to_datetime(DF_RAW["date"])

# Colonnes temporelles (recalculées pour être sûr)
DF_RAW["year"]  = DF_RAW["date"].dt.year
DF_RAW["month"] = DF_RAW["date"].dt.month
DF_RAW["doy"]   = DF_RAW["date"].dt.day_of_year

# Conversion Kelvin → Celsius si nécessaire
if "t2m_c" in DF_RAW.columns and DF_RAW["t2m_c"].mean() > 100:
    DF_RAW["t2m_c"] = DF_RAW["t2m_c"] - 273.15
if "sst_c" in DF_RAW.columns and DF_RAW["sst_c"].dropna().mean() > 100:
    DF_RAW["sst_c"] = DF_RAW["sst_c"] - 273.15

# Vent
if "wind_speed" not in DF_RAW.columns:
    if "u10" in DF_RAW.columns:
        DF_RAW["wind_speed"] = np.sqrt(DF_RAW["u10"]**2 + DF_RAW["v10"]**2)

# Saison
DF_RAW["season"] = DF_RAW["month"].map({
    12:"Hiver",1:"Hiver",2:"Hiver",
    3:"Printemps",4:"Printemps",5:"Printemps",
    6:"Été",7:"Été",8:"Été",
    9:"Automne",10:"Automne",11:"Automne",
})

# Moyenne spatiale journalière (inclut tp_mm si disponible)
_cols_avg = [c for c in ["t2m_c","sst_c","wind_speed","tp_mm"] if c in DF_RAW.columns]
DF_DAILY = (
    DF_RAW.groupby("date")[_cols_avg]
    .mean().reset_index()
)
DF_DAILY["year"]   = DF_DAILY["date"].dt.year
DF_DAILY["month"]  = DF_DAILY["date"].dt.month
DF_DAILY["doy"]    = DF_DAILY["date"].dt.day_of_year
DF_DAILY["season"] = DF_DAILY["month"].map({
    12:"Hiver",1:"Hiver",2:"Hiver",
    3:"Printemps",4:"Printemps",5:"Printemps",
    6:"Été",7:"Été",8:"Été",
    9:"Automne",10:"Automne",11:"Automne",
})

print(f"✅  {len(DF_RAW):,} lignes | Période : {DF_RAW['year'].min()} → {DF_RAW['year'].max()}")

# ══════════════════════════════════════════════════════════════════════════════
# §3  CONSTANTES
# ══════════════════════════════════════════════════════════════════════════════
VARIABLES = {
    "t2m_c":      {"label": "Température 2 m (T2M)",        "unit": "°C",  "cmap": "RdYlBu_r"},
    "sst_c":      {"label": "Température Surface Mer (SST)", "unit": "°C",  "cmap": "thermal"},
    "wind_speed": {"label": "Vitesse du Vent",               "unit": "m/s", "cmap": "Blues"},
    "tp_mm":      {"label": "Précipitations (TP)",           "unit": "mm",  "cmap": "Blues"},
}
MOIS_LONG  = {1:"Janvier",2:"Février",3:"Mars",4:"Avril",5:"Mai",6:"Juin",
              7:"Juillet",8:"Août",9:"Septembre",10:"Octobre",11:"Novembre",12:"Décembre"}
MOIS_COURT = {k:v[:3] for k,v in MOIS_LONG.items()}
YEARS      = sorted(DF_DAILY["year"].unique().tolist())
SAISONS    = ["Toutes","Hiver","Printemps","Été","Automne"]

SEUIL_CHALEUR = 30.0
SEUIL_VENT    = 10.0

C_RED  = "#ef4444"; C_BLUE = "#3b82f6"
C_ORG  = "#f97316"; C_TEAL = "#06b6d4"
C_MUT  = "#94a3b8"; C_GRID = "#e2e8f0"

# ══════════════════════════════════════════════════════════════════════════════
# §4  LAYOUT
# ══════════════════════════════════════════════════════════════════════════════
app = Dash(__name__, title="Dashboard Climatique – ERA5",
           suppress_callback_exceptions=True,
           meta_tags=[{"name":"viewport","content":"width=device-width,initial-scale=1"}])

def _card(*children, cls=""):
    return html.Div(list(children), className=f"card {cls}".strip())

def _lbl(t):
    return html.P(t, className="ctrl-lbl")

def _h3(t):
    return html.H3(t, className="section-title")

app.layout = html.Div(className="page", children=[

    # ── En-tête
    html.Header(className="header", children=[
        html.Div(className="hdr-left", children=[
            html.Span("🌍", className="hdr-globe"),
            html.Div([
                html.H1("Tableau de Bord Climatique", className="hdr-h1"),
                html.P("Afrique du Nord & Méditerranée Occidentale  ·  ERA5 CDS",
                       className="hdr-sub"),
            ]),
        ]),
        html.Div(f"{YEARS[0]} – {YEARS[-1]}  |  30-38°N / 7°W-15°E",
                 className="hdr-badge"),
    ]),

    # ── Contrôles
    _card(cls="ctrl-card", *[html.Div(className="ctrl-grid", children=[

        html.Div(className="ctrl-group span-full", children=[
            _lbl("📅  Période"),
            dcc.RangeSlider(id="sl-years",
                min=YEARS[0], max=YEARS[-1], step=1,
                value=[YEARS[0], YEARS[-1]],
                marks={y:{"label":str(y)} for y in YEARS[::2]},
                tooltip={"placement":"bottom","always_visible":False},
                allowCross=False),
        ]),

        html.Div(className="ctrl-group", children=[
            _lbl("🗓️  Mois"),
            dcc.Dropdown(id="dd-month",
                options=[{"label":"Tous les mois","value":0}]
                        +[{"label":v,"value":k} for k,v in MOIS_LONG.items()],
                value=0, clearable=False, className="dd"),
        ]),

        html.Div(className="ctrl-group", children=[
            _lbl("📊  Variable"),
            dcc.Dropdown(id="dd-var",
                options=[{"label":m["label"],"value":k} for k,m in VARIABLES.items()],
                value="t2m_c", clearable=False, className="dd"),
        ]),

        html.Div(className="ctrl-group span-full", children=[
            _lbl("🍃  Saison"),
            dcc.RadioItems(id="ri-season",
                options=[{"label":f"  {s}","value":s} for s in SAISONS],
                value="Toutes", inline=True, className="ri"),
        ]),
    ])]),

    # ── KPI
    html.Div(id="kpi-row", className="kpi-row"),

    # ── Statistiques descriptives
    _card(cls="chart-card", *[
        _h3("📋  Statistiques Descriptives"),
        html.Div(id="stats-table", className="stats-wrap"),
    ]),

    # ── Série temporelle
    _card(cls="chart-card", *[
        _h3("📈  Série Temporelle — zoom & survol activés"),
        dcc.Graph(id="g-ts",
                  config={"scrollZoom":True,"displayModeBar":True,
                          "modeBarButtonsToRemove":["select2d","lasso2d"]},
                  style={"height":"400px"}),
    ]),

    # ── Grille 2 colonnes : boxplot + corrélation
    html.Div(className="grid-2", children=[
        _card(*[
            _h3("📦  Distribution Mensuelle"),
            dcc.Graph(id="g-box", config={"displayModeBar":False},
                      style={"height":"340px"}),
        ]),
        _card(*[
            _h3("🔗  Matrice de Corrélation"),
            dcc.Graph(id="g-corr", config={"displayModeBar":False},
                      style={"height":"340px"}),
        ]),
    ]),

    # ── Grille 2 colonnes : cycle annuel + anomalies
    html.Div(className="grid-2", children=[
        _card(*[
            _h3("🔄  Cycle Annuel Moyen"),
            dcc.Graph(id="g-cycle", config={"displayModeBar":False},
                      style={"height":"320px"}),
        ]),
        _card(*[
            _h3("🚨  Anomalies par Rapport à la Moyenne"),
            dcc.Graph(id="g-anomaly", config={"displayModeBar":False},
                      style={"height":"320px"}),
        ]),
    ]),

    # ── Tendance long terme
    _card(cls="chart-card", *[
        _h3("📉  Tendance Long Terme (moyenne annuelle + régression)"),
        dcc.Graph(id="g-trend", config={"displayModeBar":False},
                  style={"height":"320px"}),
    ]),

    # ── Carte
    _card(cls="chart-card", *[
        _h3("🗺️  Carte Spatiale"),
        html.Div(className="map-ctrl", children=[
            _lbl("Année :"),
            dcc.Slider(id="sl-map-year",
                min=YEARS[0], max=YEARS[-1], step=1, value=YEARS[-1],
                marks={y:{"label":str(y)} for y in YEARS[::5]},
                tooltip={"placement":"bottom"}, className="map-sl"),
        ]),
        dcc.Graph(id="g-map", config={"scrollZoom":True},
                  style={"height":"500px"}),
    ]),

    html.Footer("Sources : ERA5 · CDS Copernicus · ECMWF  |  Projet académique 2024-2025  |  Dash + Plotly",
                className="footer"),

    dcc.Store(id="store"),
])

# ══════════════════════════════════════════════════════════════════════════════
# §5  CALLBACKS
# ══════════════════════════════════════════════════════════════════════════════

# ── Utilitaire layout (SANS xaxis/yaxis pour éviter le conflit) ──────────────
def _base(title="", ytitle=""):
    return dict(
        title=dict(text=title, font=dict(size=13,family="Inter,sans-serif"),
                   x=0, xref="paper"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#f8fafc",
        font=dict(family="Inter,sans-serif", size=11, color="#1e293b"),
        margin=dict(l=56, r=20, t=52, b=44),
        hovermode="x unified",
        hoverlabel=dict(bgcolor="#1e293b", font_color="#f1f5f9",
                        font_family="Inter,sans-serif"),
    )

def _axes(fig, xtitle="", ytitle=""):
    """Applique les axes séparément pour éviter le conflit multiple values."""
    fig.update_xaxes(title_text=xtitle, showgrid=True, gridcolor=C_GRID)
    fig.update_yaxes(title_text=ytitle, showgrid=True, gridcolor=C_GRID, zeroline=False)
    return fig


# ── 5.1 Store ────────────────────────────────────────────────────────────────
@callback(Output("store","data"),
          Input("sl-years","value"),
          Input("dd-month","value"),
          Input("ri-season","value"))
def cb_store(yr, month, season):
    mask = (DF_DAILY["year"] >= yr[0]) & (DF_DAILY["year"] <= yr[1])
    if month and month != 0:
        mask &= DF_DAILY["month"] == month
    if season and season != "Toutes":
        mask &= DF_DAILY["season"] == season
    out = DF_DAILY[mask].copy()
    out["date"] = out["date"].astype(str)
    return out.to_json(orient="split", date_format="iso")


# ── 5.2 KPI ──────────────────────────────────────────────────────────────────
@callback(Output("kpi-row","children"),
          Input("store","data"),
          Input("dd-var","value"))
def cb_kpi(jd, var):
    if not jd:
        return []
    d    = pd.read_json(jd, orient="split")
    meta = VARIABLES[var]
    ser  = d[var].dropna()
    if ser.empty:
        return [html.P("Aucune donnée.", style={"color":"#64748b"})]

    n_hot  = int((d["t2m_c"].dropna() > SEUIL_CHALEUR).sum())
    n_wind = int((d["wind_speed"].dropna() > SEUIL_VENT).sum())
    std    = ser.std()
    q75    = ser.quantile(0.75)

    specs = [
        ("🌡️", f"{ser.mean():.1f} {meta['unit']}",   f"Moyenne — {meta['label']}", "kpi-red"),
        ("📉", f"{ser.min():.1f} → {ser.max():.1f}", "Amplitude Min → Max",        "kpi-blue"),
        ("📊", f"± {std:.2f} {meta['unit']}",         "Écart-type",                 "kpi-purple"),
        ("🔥", str(n_hot),   f"Jours T2M > {SEUIL_CHALEUR:.0f}°C",  "kpi-orange"),
        ("💨", str(n_wind),  f"Jours Vent > {SEUIL_VENT:.0f} m/s",  "kpi-teal"),
        ("📈", f"{q75:.1f} {meta['unit']}",           "3ème quartile (Q3)",          "kpi-green"),
    ]
    return [
        html.Div(className=f"kpi {mod}", children=[
            html.Span(icon, className="kpi-icon"),
            html.Div(className="kpi-body", children=[
                html.Strong(val, className="kpi-val"),
                html.P(lbl, className="kpi-lbl"),
            ]),
        ])
        for icon,val,lbl,mod in specs
    ]


# ── 5.3 Tableau statistiques descriptives ─────────────────────────────────────
@callback(Output("stats-table","children"),
          Input("store","data"))
def cb_stats(jd):
    if not jd:
        return []
    d = pd.read_json(jd, orient="split")

    rows = []
    for col, meta in VARIABLES.items():
        s = d[col].dropna()
        if s.empty:
            continue
        # Détection anomalies IQR (comme dans le notebook)
        q1, q3  = s.quantile(0.25), s.quantile(0.75)
        iqr     = q3 - q1
        n_out   = int(((s < q1-1.5*iqr) | (s > q3+1.5*iqr)).sum())
        pct_out = n_out / len(s) * 100

        rows.append({
            "Variable":    meta["label"],
            "Unité":       meta["unit"],
            "Moyenne":     f"{s.mean():.2f}",
            "Médiane":     f"{s.median():.2f}",
            "Écart-type":  f"{s.std():.2f}",
            "Min":         f"{s.min():.2f}",
            "Max":         f"{s.max():.2f}",
            "Q1":          f"{q1:.2f}",
            "Q3":          f"{q3:.2f}",
            "Anomalies":   f"{n_out} ({pct_out:.1f}%)",
        })

    if not rows:
        return html.P("Pas de données.", style={"color":"#64748b"})

    df_s = pd.DataFrame(rows)
    header = [html.Tr([html.Th(c) for c in df_s.columns])]
    body   = [
        html.Tr([html.Td(df_s.iloc[i][c]) for c in df_s.columns],
                className="tr-odd" if i%2==0 else "")
        for i in range(len(df_s))
    ]
    return html.Table(className="stats-table",
                      children=[html.Thead(header), html.Tbody(body)])


# ── 5.4 Série temporelle ──────────────────────────────────────────────────────
@callback(Output("g-ts","figure"),
          Input("store","data"),
          Input("dd-var","value"))
def cb_ts(jd, var):
    if not jd:
        return go.Figure()
    d    = pd.read_json(jd, orient="split")
    d["date"] = pd.to_datetime(d["date"])
    meta = VARIABLES[var]
    ser  = d.set_index("date")[var].dropna().sort_index()

    if ser.empty:
        return go.Figure()

    # Moyenne mobile adaptée à la longueur de la série
    win = min(365, max(30, len(ser)//20))
    rm  = ser.rolling(win, center=True, min_periods=5).mean()
    rs  = ser.rolling(win, center=True, min_periods=5).std()

    fig = go.Figure()

    # Bande ±1σ
    fig.add_trace(go.Scatter(
        x=list(rm.index)+list(rm.index[::-1]),
        y=list(rm+rs)+list((rm-rs)[::-1]),
        fill="toself", fillcolor="rgba(239,68,68,0.10)",
        line=dict(color="rgba(0,0,0,0)"),
        name=f"±1σ ({win}j)", hoverinfo="skip"))

    # Journalier
    fig.add_trace(go.Scatter(
        x=ser.index, y=ser.values,
        mode="lines", name="Journalier",
        line=dict(color=C_MUT, width=1), opacity=0.5,
        hovertemplate="%{x|%d %b %Y} — %{y:.2f} "+meta["unit"]+"<extra></extra>"))

    # Moyenne mobile
    fig.add_trace(go.Scatter(
        x=rm.index, y=rm.values,
        mode="lines", name=f"Moy. mobile {win}j",
        line=dict(color=C_RED, width=2.5),
        hovertemplate="%{x|%d %b %Y} — %{y:.2f} "+meta["unit"]+"<extra></extra>"))

    fig.update_layout(**_base(f"Évolution — {meta['label']}"))
    fig.update_xaxes(
        rangeslider=dict(visible=True, thickness=0.06),
        type="date", showgrid=True, gridcolor=C_GRID)
    fig.update_yaxes(
        title_text=meta["unit"], showgrid=True,
        gridcolor=C_GRID, zeroline=False)
    fig.update_layout(legend=dict(orientation="h", y=1.12, x=0,
                                  bgcolor="rgba(0,0,0,0)"))
    return fig


# ── 5.5 Boxplot ───────────────────────────────────────────────────────────────
@callback(Output("g-box","figure"),
          Input("store","data"),
          Input("dd-var","value"))
def cb_box(jd, var):
    if not jd:
        return go.Figure()
    d = pd.read_json(jd, orient="split")
    d["date"]  = pd.to_datetime(d["date"])
    d["month"] = d["date"].dt.month
    d["mois"]  = d["month"].map(MOIS_COURT)
    meta = VARIABLES[var]

    fig = px.box(d.sort_values("month"), x="mois", y=var,
                 color="mois",
                 color_discrete_sequence=px.colors.qualitative.Pastel,
                 labels={var:f"{meta['label']} ({meta['unit']})", "mois":""},
                 points=False)
    fig.update_traces(
        hovertemplate="<b>%{x}</b><br>Médiane:%{median:.2f}<br>"
                      "Q1:%{q1:.2f} — Q3:%{q3:.2f}<extra></extra>")
    fig.update_layout(**_base("Distribution mensuelle"))
    fig.update_xaxes(showgrid=True, gridcolor=C_GRID)
    fig.update_yaxes(title_text=meta["unit"], showgrid=True,
                     gridcolor=C_GRID, zeroline=False)
    fig.update_layout(showlegend=False)
    return fig


# ── 5.6 Corrélation ───────────────────────────────────────────────────────────
@callback(Output("g-corr","figure"),
          Input("store","data"))
def cb_corr(jd):
    if not jd:
        return go.Figure()
    d    = pd.read_json(jd, orient="split")
    cols = ["t2m_c","sst_c","wind_speed","tp_mm"]
    lbls = ["T2M (°C)","SST (°C)","Vent (m/s)","Pluie (mm)"]

    # Garder seulement les colonnes présentes et non vides
    valid = [c for c in cols if c in d.columns and d[c].dropna().shape[0] > 10]
    if len(valid) < 2:
        return go.Figure()

    valid_lbls = [lbls[cols.index(c)] for c in valid]
    corr = d[valid].corr().round(3)
    z    = corr.values
    text = [[f"{v:.2f}" if not np.isnan(v) else "—" for v in row] for row in z]

    fig = go.Figure(go.Heatmap(
        z=z, x=valid_lbls, y=valid_lbls,
        colorscale="RdBu_r", zmin=-1, zmax=1,
        text=text, texttemplate="%{text}",
        textfont={"size":15},
        hovertemplate="%{y} × %{x}<br>r = %{z:.3f}<extra></extra>",
        showscale=True,
        colorbar=dict(title="r", len=0.75, thickness=13)))

    fig.update_layout(**_base("Corrélation de Pearson"))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(showgrid=False)
    return fig


# ── 5.7 Cycle annuel ──────────────────────────────────────────────────────────
@callback(Output("g-cycle","figure"),
          Input("store","data"),
          Input("dd-var","value"))
def cb_cycle(jd, var):
    if not jd:
        return go.Figure()
    d    = pd.read_json(jd, orient="split")
    d["date"] = pd.to_datetime(d["date"])
    d["doy"]  = d["date"].dt.day_of_year
    meta = VARIABLES[var]
    stats = d.groupby("doy")[var].agg(["mean","std"]).reset_index()
    doy, mean, std = stats["doy"], stats["mean"], stats["std"]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=list(doy)+list(doy[::-1]),
        y=list(mean+std)+list((mean-std)[::-1]),
        fill="toself", fillcolor="rgba(59,130,246,0.12)",
        line=dict(color="rgba(0,0,0,0)"),
        name="±1σ", hoverinfo="skip"))
    fig.add_trace(go.Scatter(
        x=doy, y=mean, mode="lines", name="Moyenne",
        line=dict(color=C_BLUE, width=2.5),
        hovertemplate="Jour %{x} — %{y:.2f} "+meta["unit"]+"<extra></extra>"))

    for xr2, lbl, col in [(80,"Éq. Printemps","#22c55e"),(172,"Sol. Été","#f97316"),
                           (264,"Éq. Automne","#a855f7"),(355,"Sol. Hiver",C_TEAL)]:
        fig.add_vline(x=xr2, line_dash="dot", line_color=col, opacity=0.7,
                      annotation_text=lbl, annotation_position="top",
                      annotation_font=dict(size=9, color=col))

    fig.update_layout(**_base("Cycle annuel moyen"))
    fig.update_xaxes(title_text="Jour de l'année", showgrid=True, gridcolor=C_GRID)
    fig.update_yaxes(title_text=meta["unit"], showgrid=True,
                     gridcolor=C_GRID, zeroline=False)
    fig.update_layout(legend=dict(orientation="h", y=1.12,
                                  bgcolor="rgba(0,0,0,0)"))
    return fig


# ── 5.8 Anomalies ─────────────────────────────────────────────────────────────
@callback(Output("g-anomaly","figure"),
          Input("store","data"),
          Input("dd-var","value"))
def cb_anomaly(jd, var):
    if not jd:
        return go.Figure()
    d    = pd.read_json(jd, orient="split")
    d["date"] = pd.to_datetime(d["date"])
    meta = VARIABLES[var]
    ser  = d.set_index("date")[var].dropna().sort_index()

    if ser.empty:
        return go.Figure()

    # Anomalie = valeur - moyenne de référence (climatologie)
    clim   = ser.groupby(ser.index.dayofyear).transform("mean")
    anomaly = ser - clim

    # Couleur selon signe
    colors = [C_RED if v >= 0 else C_BLUE for v in anomaly.values]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=anomaly.index, y=anomaly.values,
        marker_color=colors, name="Anomalie",
        hovertemplate="%{x|%d %b %Y}<br>Anomalie : %{y:+.2f} "
                      +meta["unit"]+"<extra></extra>"))
    fig.add_hline(y=0, line_color="#1e293b", line_width=1)

    fig.update_layout(**_base(f"Anomalies — {meta['label']}"))
    fig.update_xaxes(type="date", showgrid=True, gridcolor=C_GRID)
    fig.update_yaxes(title_text=f"Anomalie ({meta['unit']})",
                     showgrid=True, gridcolor=C_GRID, zeroline=False)
    return fig


# ── 5.9 Tendance long terme ───────────────────────────────────────────────────
@callback(Output("g-trend","figure"),
          Input("store","data"),
          Input("dd-var","value"))
def cb_trend(jd, var):
    if not jd:
        return go.Figure()
    d    = pd.read_json(jd, orient="split")
    meta = VARIABLES[var]

    # Moyenne annuelle
    annual = d.groupby("year")[var].mean().reset_index()
    if len(annual) < 2:
        return go.Figure()

    # Régression linéaire
    x = annual["year"].values
    y = annual[var].values
    mask = ~np.isnan(y)
    if mask.sum() < 2:
        return go.Figure()
    coef = np.polyfit(x[mask], y[mask], 1)
    trend = np.polyval(coef, x)
    delta = coef[0] * (x[-1] - x[0])
    sign  = "+" if delta >= 0 else ""

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=annual["year"], y=annual[var],
        name="Moyenne annuelle",
        marker_color=C_BLUE, opacity=0.7,
        hovertemplate="Année %{x}<br>%{y:.2f} "+meta["unit"]+"<extra></extra>"))
    fig.add_trace(go.Scatter(
        x=annual["year"], y=trend,
        mode="lines", name=f"Tendance ({sign}{coef[0]:.3f} {meta['unit']}/an)",
        line=dict(color=C_RED, width=2.5, dash="dash")))

    fig.update_layout(**_base(
        f"Tendance long terme — {meta['label']}  "
        f"({sign}{delta:.2f} {meta['unit']} sur la période)"))
    fig.update_xaxes(title_text="Année", showgrid=True, gridcolor=C_GRID)
    fig.update_yaxes(title_text=meta["unit"], showgrid=True,
                     gridcolor=C_GRID, zeroline=False)
    fig.update_layout(legend=dict(orientation="h", y=1.12,
                                  bgcolor="rgba(0,0,0,0)"))
    return fig


# ── 5.10 Carte ────────────────────────────────────────────────────────────────
@callback(Output("g-map","figure"),
          Input("dd-var","value"),
          Input("sl-map-year","value"),
          Input("ri-season","value"))
def cb_map(var, year, season):
    meta = VARIABLES[var]
    mask = DF_RAW["year"] == year
    if season and season != "Toutes":
        mask &= DF_RAW["season"] == season
    sub = DF_RAW[mask].dropna(subset=[var])
    if sub.empty:
        return go.Figure()

    mp = sub.groupby(["latitude","longitude"])[var].mean().reset_index()

    fig = px.density_mapbox(
        mp, lat="latitude", lon="longitude", z=var,
        radius=22, center=dict(lat=34, lon=4), zoom=4,
        mapbox_style="carto-positron",
        color_continuous_scale=meta["cmap"], opacity=0.82,
        labels={var: meta["unit"]},
        hover_data={"latitude":":.2f","longitude":":.2f",var:":.2f"},
        title=f"{meta['label']}  ·  {year}"
              +(f"  ·  {season}" if season != "Toutes" else ""))
    fig.update_layout(
        margin=dict(l=0,r=0,t=50,b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter,sans-serif"),
        coloraxis_colorbar=dict(title=meta["unit"], len=0.55, thickness=14))
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# §6  LANCEMENT
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("\n" + "═"*60)
    print("  🌍  Dashboard Climatique — http://127.0.0.1:8050")
    print("═"*60 + "\n")
    app.run(debug=True, host="127.0.0.1", port=8050)
